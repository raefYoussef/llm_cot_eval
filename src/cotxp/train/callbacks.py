# cotxp/training/callbacks.py
from __future__ import annotations
import os, json
from typing import List, Dict, Any
import time

from transformers import (
    TrainerCallback,
    TrainerState,
    TrainerControl,
    TrainingArguments,
)

from cotxp.evaluate.inference import generate_answers, em_from_outputs


class KeepLastKCallback(TrainerCallback):
    """
    ### Class: KeepLastKCallback
    After each save, keep only last K checkpoints (plus 'best' if present).
    """

    def __init__(self, keep_last_k: int = 3):
        self.k = keep_last_k

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kw,
    ):
        ckpts = sorted(
            [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")],
            key=lambda s: int(s.split("-")[-1]),
        )
        if len(ckpts) > self.k:
            drop = ckpts[: len(ckpts) - self.k]
            for d in drop:
                os.system(f"rm -rf '{os.path.join(args.output_dir,d)}'")


class DevEMCallback(TrainerCallback):
    """
    ### Class: DevEMCallback
    Run EM evaluation on dev rows at eval steps; write metrics_dev.json.
    """

    def __init__(
        self,
        dev_rows: List[Dict[str, Any]],
        tok,
        system_prompt: str,
        decode_cfg: Dict[str, Any],
        out_dir: str,
    ):
        self.dev_rows, self.tok, self.sys, self.dec, self.out = (
            dev_rows,
            tok,
            system_prompt,
            decode_cfg,
            out_dir,
        )

    def on_evaluate(
        self, args, state: TrainerState, control: TrainerControl, model=None, **kw
    ):
        # generate answers (greedy by default)
        outs = generate_answers(
            model,
            self.tok,
            self.dev_rows,
            self.sys,
            prompt_style="minimal",
            fewshots=[],
            max_new_tokens=self.dec.get("max_new_tokens", 192),
            temperature=(
                0.0
                if self.dec.get("strategy", "greedy") == "greedy"
                else self.dec.get("temperature", 0.7)
            ),
            top_p=self.dec.get("top_p", 0.92),
        )
        em, n, parsed = em_from_outputs(outs)
        metric = {
            "global_step": int(state.global_step),
            "em": em,
            "n": n,
            "parsed": parsed,
        }
        path = os.path.join(self.out, "metrics_dev.json")
        if os.path.exists(path):
            data = json.load(open(path, "r"))
            data["evals"].append(metric)
        else:
            data = {"evals": [metric]}
        json.dump(data, open(path, "w"), indent=2)

class TokenBudgetCallback(TrainerCallback):
    def __init__(self, target_tokens: int, log_every_batches: int = 50):
        self.target = int(target_tokens)
        self.log_every = int(log_every_batches)
        self.seen_tokens = 0
        self.seen_examples = 0
        self.t0: Optional[float] = None

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self.t0 = time.time()
        self.seen_tokens = 0
        self.seen_examples = 0

    def on_train_batch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # kwargs should include inputs/outputs
        inputs = kwargs.get("inputs")
        if inputs is not None:
            attn = inputs.get("attention_mask")
            if attn is not None:
                # count non-pad tokens in this microbatch
                self.seen_tokens += int(attn.sum().item())
            else:
                # fallback: assume all tokens count
                ids = inputs.get("input_ids")
                if ids is not None:
                    self.seen_tokens += int(ids.numel())
            ids = inputs.get("input_ids")
            if ids is not None:
                self.seen_examples += int(ids.size(0))

        # periodic logging (tokens, tokens/sec)
        if self.log_every and state.global_step % self.log_every == 0 and self.t0 is not None:
            dt = max(1e-6, time.time() - self.t0)
            toks_per_sec = self.seen_tokens / dt
            # use trainer's logging mechanism
            if hasattr(self, "trainer"):
                self.trainer.log({
                    "seen_tokens": self.seen_tokens,
                    "tokens_per_sec": toks_per_sec,
                    "tokens_per_step": self.seen_tokens / max(1, state.global_step),
                })

        # stop when budget reached
        if self.seen_tokens >= self.target:
            control.should_training_stop = True
            control.should_epoch_stop = True

    # capture trainer handle so we can call self.trainer.log(...)
    def on_init_end(self, args, state, control, **kwargs):
        self.trainer = kwargs.get("trainer", None)
        
class LossFileLoggerCallback(TrainerCallback):
    """
    ### Class: LossFileLoggerCallback
    Append train/eval metrics to a JSONL file for later analysis.
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def _write(self, record: dict) -> None:
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        rec = {
            "step": state.global_step,
            "epoch": float(state.epoch or 0.0),
            "split": "train",
        }
        rec.update(
            {k: float(v) for k, v in logs.items()
             if isinstance(v, (int, float))}
        )
        self._write(rec)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        rec = {
            "step": state.global_step,
            "epoch": float(state.epoch or 0.0),
            "split": "eval",
        }
        rec.update(
            {k: float(v) for k, v in metrics.items()
             if isinstance(v, (int, float))}
        )
        self._write(rec)

    def on_train_end(self, args, state, control, **kwargs):
        if not self._fh.closed:
            self._fh.close()