# cotxp/utils/data_paths.py
from __future__ import annotations
import os
import glob

def latest_processed_split(data_root: str, dataset: str, split: str) -> str:
    """
    Return newest processed/<hash>/<split>.jsonl path for a dataset.
    """
    pat = os.path.join(data_root, dataset, "processed", "*", f"{split}.jsonl")
    cands = glob.glob(pat)
    if not cands:
        raise FileNotFoundError(f"No processed split found: {pat}")
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]
