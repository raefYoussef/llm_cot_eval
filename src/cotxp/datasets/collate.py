# cotxp/datasets/collate.py
from __future__ import annotations
from typing import Dict, Any, List
import torch
from transformers import PreTrainedTokenizerBase


def encode_example(
    tok: PreTrainedTokenizerBase, prompt: str, target: str, max_len: int
) -> Dict[str, Any]:
    """
    ### Function: encode_example
    Encode prompt/target separately; mask prompt labels.
    """
    p = tok(prompt, add_special_tokens=False).input_ids
    t = tok(target, add_special_tokens=False).input_ids
    max_p = max_len - 1 - len(t)
    if max_p < 0:
        t = t[-(max_len - 1) :]
        p = []
    elif len(p) > max_p:
        p = p[-max_p:]
    ids = p + t + [tok.eos_token_id]
    labels = [-100] * len(p) + t + [tok.eos_token_id]
    attn = [1] * len(ids)
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}


class SimpleDataCollator:
    """
    ### Class: SimpleDataCollator
    Right-pad to batch max length.
    """

    def __init__(self, tok: PreTrainedTokenizerBase):
        self.tok = tok

    def __call__(self, feats: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        L = max(len(f["input_ids"]) for f in feats)
        pad = self.tok.pad_token_id
        ids = [f["input_ids"] + [pad] * (L - len(f["input_ids"])) for f in feats]
        lab = [f["labels"] + [-100] * (L - len(f["labels"])) for f in feats]
        att = [
            f["attention_mask"] + [0] * (L - len(f["attention_mask"])) for f in feats
        ]
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(lab),
            "attention_mask": torch.tensor(att),
        }


if __name__ == "__main__":

    class T:
        pad_token_id = 0
        eos_token_id = 1

    def _enc(x, **k):
        return type("O", (object,), {"input_ids": list(range(len(x)))})
