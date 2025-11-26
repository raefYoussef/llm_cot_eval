# cotxp/datasets/processed_jsonl.py
from __future__ import annotations
import json
from typing import List, Dict, Any, Optional
from transformers import PreTrainedTokenizerBase

from cotxp.templates.prompting import apply_chat_prompt, build_assistant_target
from cotxp.datasets.collate import encode_example


class ProcessedJsonlDataset:
    """
    ### Class: ProcessedJsonlDataset
    Loads processed JSONL and builds masked LM features on-the-fly.
    """

    def __init__(
        self,
        path: str,
        tok: PreTrainedTokenizerBase,
        system_prompt: str,
        regime: str,
        R_max: int,
        max_seq_len: int,
        return_meta: bool = False,
        answer_anchor: str = "Final Answer:",
    ):
        with open(path, "r", encoding="utf-8") as f:
            self.rows = [json.loads(l) for l in f if l.strip()]
        self.tok = tok
        self.sys = system_prompt
        self.regime = regime
        self.R_max = R_max
        self.max_len = max_seq_len
        self.return_meta = return_meta
        self.answer_anchor = answer_anchor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        ex = self.rows[i]

        # question → user message → chat prompt
        prompt = apply_chat_prompt(self.tok, self.sys, ex["question"])

        # build target text (rationale + EOR + anchor + final)
        target = build_assistant_target(
            regime=self.regime,
            rationale=ex.get("rationale", ""),
            final=ex.get("final", ""),
            R_max=self.R_max,
            answer_anchor=self.answer_anchor,
        )

        # encode and (optionally) add segment_ids inside encode_example
        feat = encode_example(
            tok=self.tok,
            prompt=prompt,
            target=target,
            max_len=self.max_len,
            answer_anchor=self.answer_anchor,
        )

        if self.return_meta:
            feat["_id"] = ex.get("id")

        return feat


if __name__ == "__main__":
    pass
