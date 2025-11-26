# cotxp/datasets/collate.py
from __future__ import annotations
from typing import Dict, Any, List, Tuple
import torch
from transformers import PreTrainedTokenizerBase


def split_target_segments(
    tok: PreTrainedTokenizerBase,
    target: str,
    answer_anchor: str | None,
) -> Tuple[List[int], List[int]]:
    """
    ### Function: split_target_segments
    Tokenize target into rationale/final segments + segment_ids.
    """
    if answer_anchor and answer_anchor in target:
        rat_text, rest = target.split(answer_anchor, 1)
        rat_ids = tok(rat_text, add_special_tokens=False).input_ids
        final_text = answer_anchor + rest
        final_ids = tok(final_text, add_special_tokens=False).input_ids
        t_ids = rat_ids + final_ids
        seg_ids = [1] * len(rat_ids) + [2] * len(final_ids)
    else:
        t_ids = tok(target, add_special_tokens=False).input_ids
        seg_ids = [2] * len(t_ids)
    return t_ids, seg_ids

def encode_example(
    tok: PreTrainedTokenizerBase,
    prompt: str,
    target: str,
    max_len: int,
    answer_anchor: str | None = None,
) -> Dict[str, Any]:
    """
    ### Function: encode_example
    Encode prompt/target; mask prompt labels; add segment_ids.
    """
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    t_ids, seg_t = split_target_segments(tok, target, answer_anchor)

    max_p = max_len - 1 - len(t_ids)
    if max_p < 0:
        keep = max_len - 1
        t_ids = t_ids[-keep:]
        seg_t = seg_t[-keep:]
        p_ids = []
    elif len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]

    eos_id = tok.eos_token_id
    input_ids = p_ids + t_ids + [eos_id]
    labels = [-100] * len(p_ids) + t_ids + [eos_id]
    seg_prompt = [0] * len(p_ids)
    segment_ids = seg_prompt + seg_t + [2]  # treat EOS as final
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "segment_ids": segment_ids,
    }


class SimpleDataCollator:
    """
    ### Class: SimpleDataCollator
    Right-pad to batch max length.
    """

    def __init__(self, tok: PreTrainedTokenizerBase):
        self.tok = tok

    def __call__(self, feats: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        L = max(len(f["input_ids"]) for f in feats)
        pad_id = self.tok.pad_token_id

        def pad_list(xs, pad_val):
            return xs + [pad_val] * (L - len(xs))

        ids = [pad_list(f["input_ids"], pad_id) for f in feats]
        lab = [pad_list(f["labels"], -100) for f in feats]
        att = [pad_list(f["attention_mask"], 0) for f in feats]

        batch = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.long),
            "attention_mask": torch.tensor(att, dtype=torch.long),
        }

        if "segment_ids" in feats[0]:
            seg = [pad_list(f["segment_ids"], 0) for f in feats]
            batch["segment_ids"] = torch.tensor(seg, dtype=torch.long)

        return batch


if __name__ == "__main__":

    class T:
        pad_token_id = 0
        eos_token_id = 1

    def _enc(x, **k):
        return type("O", (object,), {"input_ids": list(range(len(x)))})
