# cotxp/data/adapters/gsm8k.py
from __future__ import annotations
import random
from typing import Dict, Any, List, Tuple

from cotxp.data.normalize import normalize_answer_text


def split_gsm8k_train_dev(
    ds, dev_frac: float = 0.10, seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """
    ### Function: split_gsm8k_train_dev
    Deterministic 90/10 split from HF 'train'.
    """
    n = len(ds["train"])
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    k = max(1, int(n * dev_frac))
    dev_ids = set(idxs[:k])
    return [ds["train"][i] for i in range(n) if i not in dev_ids], [
        ds["train"][i] for i in range(n) if i in dev_ids
    ]


def extract_gsm8k_fields(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    ### Function: extract_gsm8k_fields
    Split 'answer' on last '####': rationale + final.
    """
    ans = (example.get("answer") or "").strip()
    parts = ans.rsplit("####", 1)
    rationale, final = (
        (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (ans, "")
    )
    return {
        "id": example.get("id", None),
        "dataset": "gsm8k",
        "question": (example.get("question") or "").strip(),
        "rationale": rationale,
        "final": final,
        "final_norm": normalize_answer_text(final) if final else "",
        "formula_expr": None,
        "formula_source": None,
    }


if __name__ == "__main__":
    ex = {"question": "q", "answer": "work\n#### 12"}
    out = extract_gsm8k_fields(ex)
    assert out["final_norm"] == "12" and "rationale" in out
