# cotxp/eval/evaluate.py
from __future__ import annotations
import os
import json
import time
import math
import argparse
import datetime
from typing import Dict, Any, Optional, List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm
from transformers import GenerationConfig
from peft import PeftModel

from cotxp.configs.config import load_config, config_hash
from cotxp.models.peft_loader import load_tokenizer, load_base_model
from cotxp.datasets.processed_jsonl_dataset import ProcessedJsonlDataset
from cotxp.datasets.concat_jsonl_dataset import ConcatJsonlDataset
from cotxp.datasets.collate import SimpleDataCollator
from cotxp.utils.data_paths import latest_processed_split as _latest_processed_split
from cotxp.utils.checkpoints import pick_run_and_adapter_dir
from cotxp.data.normalize import parse_final_from_output, answers_match
from cotxp.templates.prompting import build_user_text, apply_chat_prompt


# -------------------------
# Helpers
# -------------------------

def _now_tag() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def _build_dataset(cfg: Dict[str, Any], tok, split: str):
    """
    ### Function: _build_dataset
    Build a ProcessedJsonlDataset (or concat) for the given split.
    """
    pr, ds = cfg["paths"], cfg["data"]
    regime = cfg["regime"]["id"]
    R_max = cfg["regime"].get("R_max", 0 if regime == "da" else 128)
    max_len = cfg["base_model"].get("max_seq_len", 2048)
    sys_prompt = cfg["base_model"].get("system_prompt", "You are a careful math tutor.")
    answer_anchor = cfg["prompting"]["assistant_prefix"].strip() or "Final Answer:"
    parts = []
    names = ds["eval_datasets"] if split != "train" else ds["datasets"]
    for name in names:
        p = _latest_processed_split(pr["data_root"], name, ds["splits"][split])
        parts.append(
            ProcessedJsonlDataset(
                p,
                tok,
                system_prompt=sys_prompt,
                regime=regime,
                R_max=R_max,
                max_seq_len=max_len,
                answer_anchor=answer_anchor,
            )
        )
    return ConcatJsonlDataset(parts) if len(parts) > 1 else parts[0]


def load_model_and_tokenizer(
    cfg: Dict[str, Any],
    run_or_ckpt: str,
    device_map: Dict[str, int] | None = None,
    use_adapter: bool | None = None,
):
    """
    ### Function: load_model_and_tokenizer
    Load tokenizer, base model, and (optionally) attach PEFT adapter from a run or checkpoint.
    """
    if device_map is None:
        device_map = {"": 0}

    bm, pe = cfg["base_model"], cfg["peft"]

    # Decide whether to use adapter: config default, optionally overridden by caller
    if use_adapter is None:
        use_adapter = cfg.get("inference", {}).get("use_adapter", True)

    tok = load_tokenizer(bm["model_id"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base = load_base_model(bm["model_id"], pe["method"], device_map=device_map)

    if use_adapter:
        run_root, adapter_dir = pick_run_and_adapter_dir(run_or_ckpt)
        adapter_cfg = os.path.join(adapter_dir, "adapter_config.json")

        if not os.path.exists(adapter_cfg):
            print(f"[warn] No adapter_config.json in {adapter_dir}; falling back to base model only.")
            model = base
        else:
            model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
            model.set_adapter("default")
            print(f"[info] Loaded PEFT adapter from {adapter_dir}")
    else:
        print("[info] inference.use_adapter is False – using base model only (no adapter).")
        model = base

    # Ensure generation uses explicit pad/eos (silences warnings)
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    model.config.pad_token_id = pad_id
    model.config.eos_token_id = eos_id
    gen_cfg = GenerationConfig.from_model_config(model.config)
    gen_cfg.pad_token_id = pad_id
    gen_cfg.eos_token_id = eos_id
    model.generation_config = gen_cfg

    model.eval()
    return model, tok


def evaluate_loss_only(
    cfg: Dict[str, Any],
    model,
    tok,
    split: str,
    limit: Optional[int] = None,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """
    ### Function: evaluate_loss_only
    Compute average LM loss + perplexity on a split.
    """
    ds = _build_dataset(cfg, tok, split)
    if limit:
        ds = Subset(ds, list(range(min(limit, len(ds)))))
    collator = SimpleDataCollator(tok)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collator,
    )

    device = next(model.parameters()).device
    n, loss_sum = 0, 0.0
    t0 = time.time()
    with torch.no_grad():
        for batch in tqdm(dl, desc=f"loss[{split}]", unit="batch"):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            bs = batch["input_ids"].size(0)
            loss_sum += float(out.loss.detach().cpu()) * bs
            n += bs
    dt = time.time() - t0
    eval_loss = loss_sum / max(1, n)
    return {
        "split": split,
        "count": n,
        "eval_loss": eval_loss,
        "eval_ppl": math.exp(eval_loss) if eval_loss < 20 else float("inf"),
        "runtime_sec": dt,
        "samples_per_sec": n / dt if dt > 0 else 0.0,
    }


# ---- Answer confidence + calibration helpers ----

def _find_subsequence(hay: List[int], needle: List[int]) -> int:
    """
    ### Function: _find_subsequence
    Return first index where needle appears in hay, or -1.
    """
    if not needle:
        return -1
    n = len(needle)
    m = len(hay)
    for i in range(m - n + 1):
        if hay[i : i + n] == needle:
            return i
    return -1


def _token_logprobs_from_scores(
    scores: List[torch.Tensor], gen_ids_new: List[int]
) -> List[float]:
    """
    ### Function: _token_logprobs_from_scores
    Given generation scores and chosen ids, return per-step logprobs.
    """
    out: List[float] = []
    for t, logits in enumerate(scores):
        # logits shape: (1, V); gen_ids_new[t] is the chosen token at step t
        lp = torch.log_softmax(logits[0], dim=-1)
        out.append(float(lp[gen_ids_new[t]].detach().cpu()))
    return out


def _compute_ece(
    confs: List[float],
    correct: List[bool],
    num_bins: int = 10,
) -> Dict[str, Any]:
    """
    ### Function: _compute_ece
    Compute Expected Calibration Error from per-example confidence and correctness.
    """
    if not confs:
        return {"ece": None, "num_bins": num_bins, "bins": []}

    # Clamp to [0,1]
    confs = [max(0.0, min(1.0, float(c))) for c in confs]
    correct = [1.0 if bool(c) else 0.0 for c in correct]

    total = len(confs)
    ece = 0.0
    bins: List[Dict[str, Any]] = []
    edges = [i / num_bins for i in range(num_bins + 1)]

    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        idx = [
            i
            for i, c in enumerate(confs)
            if (c >= lo and (c < hi or (b == num_bins - 1 and c <= hi)))
        ]
        if not idx:
            continue
        bin_confs = [confs[i] for i in idx]
        bin_corr = [correct[i] for i in idx]
        mean_conf = sum(bin_confs) / len(bin_confs)
        acc = sum(bin_corr) / len(bin_corr)
        frac = len(idx) / total
        ece += frac * abs(acc - mean_conf)
        bins.append(
            {
                "lo": lo,
                "hi": hi,
                "mean_conf": mean_conf,
                "acc": acc,
                "frac": frac,
                "count": len(idx),
            }
        )

    return {"ece": float(ece), "num_bins": num_bins, "bins": bins}


# -------------------------
# EM eval with confidence, truncation, latency
# -------------------------

def evaluate_em(
    cfg: Dict[str, Any],
    model,
    tok,
    split: str,
    limit: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
    style_override: Optional[str] = None,
    fewshot_file_override: Optional[str] = None,
    save_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ### Function: evaluate_em
    Run EM-style evaluation with decoding, latency & calibration stats.
    """
    regime = cfg["regime"]["id"]
    R_max = cfg["regime"].get("R_max", 0 if regime == "da" else 128)
    prompting = cfg.get("prompting", {})
    style = style_override or prompting.get("style", "minimal")
    fewshot_file = (
        fewshot_file_override or prompting.get("cot", {}).get("fewshot_file")
    )
    sys_prompt = cfg["base_model"].get(
        "system_prompt", "You are a careful math tutor."
    )
    hint_text = prompting.get("cot", {}).get("hint_text")

    # answer anchor (used both in prompting + confidence extraction)
    answer_anchor = prompting.get("assistant_prefix", "Final Answer:").strip() or "Final Answer:"

    # Few-shot exemplars if requested
    fewshots = None
    if style == "cot_fewshot" and fewshot_file and os.path.isfile(fewshot_file):
        fewshots = []
        with open(fewshot_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                fewshots.append(json.loads(line))

    # Load raw rows for split
    pr, ds = cfg["paths"], cfg["data"]
    p = _latest_processed_split(
        pr["data_root"], ds["eval_datasets"][0], ds["splits"][split]
    )
    rows: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break

    # Decode budget
    default_cap = (R_max + 32) if regime != "da" else 32
    cap = int(max_new_tokens or default_cap)

    # Anchor tokens for answer span
    fa_ids = tok(answer_anchor, add_special_tokens=False).input_ids
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []

    device = next(model.parameters()).device

    ok, total = 0, 0
    truncations = 0
    tokens_in_sum, tokens_out_sum, lat_sum = 0, 0, 0
    conf_vals: List[float] = []
    conf_correct: List[bool] = []

    preds_out: List[Dict[str, Any]] = []
    t0 = time.time()

    for r in tqdm(rows, desc=f"EM[{split}]", unit="ex"):
        # Build user text (minimal / cot_hint / cot_fewshot) and wrap as chat
        user_text = build_user_text(
            r["question"],
            style,
            fewshots,
            answer_anchor,
            hint_text,
        )
        prompt = apply_chat_prompt(tok, sys_prompt, user_text)
        enc = tok(prompt, return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]

        t1 = time.time()
        out = model.generate(
            **enc,
            do_sample=False,
            num_beams=1,
            max_new_tokens=cap,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        t2 = time.time()

        seq = out.sequences[0]
        gen_ids = seq[in_len:]
        text = tok.decode(gen_ids, skip_special_tokens=True)

        span, pred_norm = "", ""
        try:
            span, pred_norm = parse_final_from_output(text)
        except Exception:
            span, pred_norm = "", ""

        gold_norm = r.get("final_norm", "")
        is_ok = bool(
            pred_norm and gold_norm and answers_match(pred_norm, gold_norm)
        )
        ok += int(is_ok)
        total += 1

        # Lengths & truncation detection
        out_len = seq.shape[0] - in_len
        tokens_in_sum += in_len
        tokens_out_sum += out_len
        lat = int((t2 - t1) * 1000)
        lat_sum += lat

        saw_eos = any(tid in eos_ids for tid in seq[in_len:].tolist())
        truncated = (out_len >= cap) and not saw_eos
        truncations += int(truncated)

        # Answer confidence (mean token prob over answer tokens after anchor)
        ans_conf: Optional[float] = None
        gen_new = seq[in_len:].tolist()
        anchor_pos = _find_subsequence(gen_new, fa_ids)
        if anchor_pos != -1 and out.scores:
            logps = _token_logprobs_from_scores(out.scores, gen_new)
            start = anchor_pos + len(fa_ids)
            eos_rel = None
            for j, tid in enumerate(gen_new):
                if tid in eos_ids:
                    eos_rel = j
                    break
            end = eos_rel if eos_rel is not None else len(gen_new)
            if end > start:
                sl = logps[start:end]
                ans_conf = math.exp(sum(sl) / len(sl))

        if ans_conf is not None:
            conf_vals.append(ans_conf)
            conf_correct.append(is_ok)

        preds_out.append(
            {
                "id": r.get("id"),
                "dataset": r.get("dataset", "unknown"),
                "question": r["question"],
                "user_text": user_text,
                "prompt_text": prompt,
                "gold": r.get("final", ""),
                "gold_norm": gold_norm,
                "pred_text": text,
                "pred_span": span,
                "pred_norm": pred_norm,
                "correct": bool(is_ok),
                "tokens_in": int(in_len),
                "tokens_out": int(out_len),
                "latency_ms": lat,
                "truncated": bool(truncated),
                "answer_confidence": ans_conf,
                "gen_ids": gen_ids.tolist(),
            }
        )

    dt = time.time() - t0
    n = max(1, len(preds_out))
    calib = (
        _compute_ece(conf_vals, conf_correct, num_bins=10)
        if conf_vals
        else {"ece": None, "num_bins": 10, "bins": []}
    )

    metrics = {
        "split": split,
        "count": total,
        "em": ok / max(1, total),
        "truncation_rate": truncations / max(1, total),
        "runtime_sec": dt,
        "avg_latency_ms": lat_sum / n,
        "avg_tokens_in": tokens_in_sum / n,
        "avg_tokens_out": tokens_out_sum / n,
        "decode_max_new_tokens": cap,
        "style": style,
        "answer_conf_stats": {
            "mean": float(sum(conf_vals) / len(conf_vals)) if conf_vals else None
        },
        "efficiency": {
            "em_per_1k_gen_tokens": (ok / max(1, tokens_out_sum)) * 1000.0
        },
        "calibration": calib,
    }

    if save_dir:
        _ensure_dir(save_dir)
        # always write predictions; metrics.json will be written by run_eval / main()
        with open(
            os.path.join(save_dir, "predictions.jsonl"),
            "w",
            encoding="utf-8",
        ) as w:
            for row in preds_out:
                w.write(json.dumps(row, ensure_ascii=False) + "\n")

    return metrics


# -------------------------
# Library entry point for eval (used by CLI and sweeps)
# -------------------------

def run_eval(
    cfg: Dict[str, Any],
    run_dir: str,
    split: str,
    *,
    loss_only: bool,
    em: bool,
    limit: Optional[int] = None,
    max_new: Optional[int] = None,
    style_override: Optional[str] = None,
    fewshot_file_override: Optional[str] = None,
    eval_tag: Optional[str] = None,
    use_adapter: Optional[bool] = None,
    device_map: Optional[Dict[str, int]] = None,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ### Function: run_eval
    Load model + tokenizer, run loss-only and/or EM eval, optionally write metrics.json.
    Returns a summary dict with keys 'loss_eval' and/or 'em_eval'.
    """
    if device_map is None:
        device_map = {"": 0}

    model, tok = load_model_and_tokenizer(
        cfg,
        run_dir,
        device_map=device_map,
        use_adapter=use_adapter,
    )

    summary: Dict[str, Any] = {
        "config_hash": config_hash(cfg),
        "run": run_dir,
        "split": split,
    }

    if loss_only:
        m_loss = evaluate_loss_only(
            cfg, model, tok, split, limit=limit, batch_size=1
        )
        summary["loss_eval"] = m_loss

    if em:
        m_em = evaluate_em(
            cfg,
            model,
            tok,
            split,
            limit=limit,
            max_new_tokens=max_new,
            style_override=style_override,
            fewshot_file_override=fewshot_file_override,
            save_dir=out_dir,
        )
        m_em["eval_tag"] = eval_tag or m_em.get("style")
        summary["em_eval"] = m_em

    if out_dir is not None:
        _ensure_dir(out_dir)
        with open(os.path.join(out_dir, "metrics.json"), "w") as w:
            json.dump(summary, w, indent=2)

    return summary


# -------------------------
# CLI
# -------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="Run root or a checkpoint dir")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--loss-only", action="store_true")
    ap.add_argument("--em", action="store_true")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--style", default=None, help="override prompting.style")
    ap.add_argument("--fewshot-file", default=None)
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--no-adapter", action="store_true", help="Force eval to use base model only (ignore PEFT adapter)")
    args = ap.parse_args()

    cfg = load_config(args.config)

    # Decide on adapter usage: config default, overridden by CLI if needed
    cfg_use_adapter = cfg.get("inference", {}).get("use_adapter", True)
    if args.no_adapter:
        cfg_use_adapter = False

    tag = args.out_tag or _now_tag()
    out_dir = _ensure_dir(os.path.join(args.run, "eval", f"{args.split}-{tag}"))

    summary = run_eval(
        cfg,
        args.run,
        args.split,
        loss_only=args.loss_only,
        em=args.em,
        limit=args.limit,
        max_new=args.max_new,
        style_override=args.style,
        fewshot_file_override=args.fewshot_file,
        eval_tag=args.out_tag,
        use_adapter=cfg_use_adapter,
        device_map={"": 0},
        out_dir=out_dir,
    )

    # CLI visibility
    print(f"[ok] wrote: {out_dir}")


if __name__ == "__main__":
    main()
