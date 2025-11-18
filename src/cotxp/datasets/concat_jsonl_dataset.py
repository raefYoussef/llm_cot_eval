# cotxp/datasets/concat.py
from __future__ import annotations
from typing import List, Dict, Any, Tuple
from cotxp.datasets.processed_jsonl_dataset import ProcessedJsonlDataset


class ConcatJsonlDataset:
    """
    ### Class: ConcatJsonlDataset
    Concatenate multiple ProcessedJsonlDataset objects.
    """

    def __init__(self, parts: List[ProcessedJsonlDataset]):
        self.parts = parts
        self.offsets = []
        n = 0
        for p in parts:
            self.offsets.append(n)
            n += len(p)
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # binary search would be overkill; linear scan is fine for few parts
        for base, ds in zip(self.offsets, self.parts):
            if idx < base + len(ds):
                return ds[idx - base]
        raise IndexError(idx)
