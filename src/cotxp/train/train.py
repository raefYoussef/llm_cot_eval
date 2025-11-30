# cotxp/train/train.py
from __future__ import annotations
import os
import json
import glob
import random
import argparse
import math
import warnings

# Silence the specific PEFT warning about missing config / vocab
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"Could not find a config file in .* - will assume that the vocabulary was not modified\.",
)

import torch
from torch.utils.data import DataLoader
import numpy as np
from transformers import Trainer, TrainingArguments

from cotxp.configs.config import *
from cotxp.utils.data_paths import latest_processed_split
from cotxp.models.peft_loader import load_tokenizer, load_base_model, apply_lora
from cotxp.datasets.processed_jsonl_dataset import ProcessedJsonlDataset
from cotxp.datasets.concat_jsonl_dataset import ConcatJsonlDataset
from cotxp.datasets.collate import SimpleDataCollator
from cotxp.train.callbacks import KeepLastKCallback, DevEMCallback, TokenBudgetCallback, LossFileLoggerCallback
from cotxp.train.weighted_trainer import WeightedRationaleTrainer

torch.backends.cuda.matmul.allow_tf32 = True

# -------------------------
# Helpers
# -------------------------


def set_seeds(seed: int, deterministic: bool) -> None:
    """
    ### Function: set_seeds
    Seed Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _load_dev_rows(path: str, limit: int | None = None):
    """
    ### Function: _load_dev_rows
    Load JSONL rows for DevEMCallback (id/question/final_norm).
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(
                {
                    "id": r.get("id"),
                    "question": r["question"],
                    "final_norm": r["final_norm"],
                    "final": r.get("final", ""),
                }
            )
            if limit and len(rows) >= limit:
                break
    return rows

def estimate_tokens_per_step(dataset, collator, batch_size: int, grad_accum: int, samples: int = 8) -> int:
    dl = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collator)
    total_tokens, batches = 0, 0
    for batch in dl:
        attn = batch.get("attention_mask")
        total_tokens += int(attn.sum().item()) if attn is not None else int(batch["input_ids"].numel())
        batches += 1
        if batches >= samples:
            break
    avg_tokens_per_micro = total_tokens / max(1, batches)
    return int(avg_tokens_per_micro * grad_accum)

# -------------------------
# Main
# -------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    compute = cfg.get("compute", {})
    set_env(cfg)
    set_seeds(cfg.get("seed", 0), compute.get("torch_deterministic", False))
    run_dir = make_run_dir(cfg)

    # Save frozen config + manifest scaffold
    cfg_hash = config_hash(cfg)
    write_frozen_config(run_dir, cfg)
    manifest = {
        "experiment_id": cfg["experiment_id"],
        "seed": cfg["seed"],
        "config_hash": cfg_hash,
        "run_dir": run_dir,
    }
    json.dump(manifest, open(os.path.join(run_dir, "manifest.json"), "w"), indent=2)

    # Tokenizer / Model (LoRA/QLoRA)
    model_cfg = cfg["base_model"]
    peft_cfg = cfg["peft"]
    tok = load_tokenizer(model_cfg["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    devices = compute.get("devices", None)
    device_map = resolve_device_map(devices)
    model = load_base_model(model_cfg["model_id"], peft_cfg["method"], device_map=device_map)

    # PEFT
    peft_enabled = peft_cfg.get("enabled", True)
    
    # optional: gradient checkpointing + freeze embeddings
    if peft_cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
    if not peft_cfg.get("train_embeddings", False):
        if hasattr(model, "get_input_embeddings"):
            model.get_input_embeddings().weight.requires_grad_(False)

    # Apply LoRA only if enabled
    if peft_enabled:
        model = apply_lora(
            model,
            r=peft_cfg.get("r", 16),
            alpha=peft_cfg.get("alpha", 32),
            dropout=peft_cfg.get("dropout", 0.05),
            target_modules=peft_cfg.get("target_modules", None),
        )
        model.print_trainable_parameters()
    else:
        print("[info] peft.enabled is False - using base model without adapters.")

    # Training
    train_cfg = cfg["train"]
    sch_cfg = train_cfg["schedule"]
    opt_cfg = train_cfg["optimizer"]
    do_train = train_cfg.get("do_train", True)

    # Early exit: base-only run, no training (prompt-only baseline)
    if not do_train:
        print("[info] train.do_train is False - saving model and exiting without training.")
        tok.save_pretrained(run_dir)
        model.save_pretrained(run_dir)
        print(f"[OK] Saved base model (no training) to {run_dir}")
        return

    # Datasets
    prompting_cfg = cfg["prompting"]
    path_cfg = cfg["paths"]
    ds_cfg = cfg["data"]
    regime = cfg["regime"]["id"]
    R_max = cfg.get("regime", {}).get("R_max", 128 if regime != "da" else 0)
    answer_anchor = prompting_cfg.get("assistant_prefix", "Final Answer:")
    max_len = model_cfg.get("max_seq_len", 2048)
    sys_prompt = model_cfg.get("system_prompt", "You are a careful math tutor.")
    train_parts, dev_parts = [], []
    for name in ds_cfg["datasets"]:
        tr_path = latest_processed_split(
            path_cfg["data_root"], name, ds_cfg["splits"]["train"]
        )
        train_parts.append(
            ProcessedJsonlDataset(tr_path, tok, sys_prompt, regime, R_max, max_len, answer_anchor=answer_anchor)
        )
    for name in ds_cfg["eval_datasets"]:
        dv_path = latest_processed_split(
            path_cfg["data_root"], name, ds_cfg["splits"]["dev"]
        )
        dev_parts.append(
            ProcessedJsonlDataset(dv_path, tok, sys_prompt, regime, R_max, max_len, answer_anchor=answer_anchor)
        )
    train_ds = (
        ConcatJsonlDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
    )
    dev_ds = ConcatJsonlDataset(dev_parts) if len(dev_parts) > 1 else dev_parts[0]

    collator = SimpleDataCollator(tok)
    
    # Trainer
    report_to = []
    if cfg.get("logging", {}).get("tensorboard", False):
        report_to.append("tensorboard")

    budget = cfg["budget"]
    mode = budget.get("id", "steps")
    
    if mode in ("tokens", "both"):
        toks_per_step = estimate_tokens_per_step(train_ds, collator, cfg["train"]["batch_size"], cfg["train"]["grad_accum"], samples=8)
        est_steps = max(1, math.ceil(budget["target_train_tokens"] / max(1, toks_per_step)))
        # Use the estimate for a clean tqdm; token callback will enforce the exact stop.
        max_steps = est_steps
    else:
        max_steps = cfg["budget"]["max_steps"]

    args_tr = TrainingArguments(
        output_dir=run_dir,
        per_device_train_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        max_grad_norm=train_cfg.get("grad_clip", 1.0),
        learning_rate=opt_cfg["lr"],
        weight_decay=opt_cfg.get("weight_decay", 0.0),
        warmup_steps=sch_cfg.get("warmup_steps", 0),
        num_train_epochs=1e9,  # use max_steps or max_tokens instead
        max_steps=max_steps,
        logging_steps=max(5, train_cfg["eval_every_steps"]),
        save_steps=train_cfg["save_every_steps"],
        eval_strategy="steps",
        eval_steps=train_cfg["eval_every_steps"],
        lr_scheduler_type="cosine",
        dataloader_pin_memory=True,
        report_to=report_to,
        gradient_checkpointing=peft_cfg.get("gradient_checkpointing", False),
        dataloader_num_workers=0,
        group_by_length=True, # Reduce padding waste
        remove_unused_columns=False,
        
        # Precision: fp16 on RTX A6000; TF32 for speed
        fp16=True,
        bf16=False,
        torch_compile=False,                       
        tf32=True,                     
        
        # Eval
        prediction_loss_only=True,
        per_device_eval_batch_size=4,
        eval_accumulation_steps=8,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        load_best_model_at_end=True,
        save_total_limit=train_cfg.get("keep_last_k", 3),
    )

    loss_cfg = train_cfg.get("loss", {})
    use_seg_weights = loss_cfg.get("use_segment_weights", False)
    
    # Weighted trainer
    if use_seg_weights:
        trainer = WeightedRationaleTrainer(
            model=model,
            args=args_tr,
            data_collator=collator,
            train_dataset=train_ds,
            eval_dataset=dev_ds,
            rationale_weight=loss_cfg.get("rationale_weight", 1.0),
            answer_weight=loss_cfg.get("answer_weight", 1.0),
        )
    else:
        trainer = Trainer(
            model=model,
            args=args_tr,
            data_collator=collator,
            train_dataset=train_ds,
            eval_dataset=dev_ds,
        )

    # Callbacks
    # Token based budget
    if mode in ("tokens", "both") and budget.get("target_train_tokens"):
        trainer.add_callback(TokenBudgetCallback(
            target_tokens=int(budget["target_train_tokens"]),
            log_every_batches=int(train_cfg.get("log_every_batches", 50)),
        ))
    
    # Loss / metrics file logger (JSONL)
    loss_log_path = os.path.join(run_dir, "loss_log.jsonl")
    trainer.add_callback(LossFileLoggerCallback(loss_log_path))
    
    # # keep-last-k + dev EM (greedy, minimal)
    # k = train_cfg.get("keep_last_k", 3)
    # trainer.add_callback(KeepLastKCallback(keep_last_k=k))

    # Dev EM callback reads raw rows (for exact EM via parsing)
    if cfg.get("metrics", {}).get("compute", {}).get("em", False):
        dev_raw_path = latest_processed_split(
            path_cfg["data_root"], ds_cfg["eval_datasets"][0], ds_cfg["splits"]["dev"]
        )
        dev_rows = _load_dev_rows(dev_raw_path, limit=400) 
        dec = {"strategy": "greedy", "max_new_tokens": 32}
        trainer.add_callback(DevEMCallback(dev_rows, tok, sys_prompt, dec, run_dir))

    # Train
    trainer.train()
    trainer.save_model(run_dir)

    # Handle best checkpoint    
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Best metric:", trainer.state.best_metric)

    # make a handy symlink/folder copy
    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt:
        dst = os.path.join(args_tr.output_dir, "best")
        try:
            if os.path.islink(dst) or os.path.exists(dst):
                os.remove(dst)
            os.symlink(best_ckpt, dst, target_is_directory=True)
        except Exception:
            pass  # symlinks may need sudo on some filesystems
        
    print(f"[OK] Finished. Run dir: {run_dir}")


if __name__ == "__main__":
    main()
