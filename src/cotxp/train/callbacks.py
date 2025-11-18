# cotxp/training/callbacks.py
from __future__ import annotations
import os, json
from typing import List, Dict, Any

from transformers import (
    TrainerCallback,
    TrainerState,
    TrainerControl,
    TrainingArguments,
)

from cotxp.evaluate.eval import generate_answers, em_from_outputs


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
