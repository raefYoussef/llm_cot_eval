# cotxp/data/utils.py
from __future__ import annotations
import hashlib
import json
import os
from typing import Iterable, Dict, Any, List


def pick_field(ex: Dict[str, Any], keys) -> str:
    """
    ### Function: pick_field
    Return first present key's string value or ''.
    """
    for k in keys:
        v = ex.get(k)
        if v:
            return str(v).strip()
    return ""


def sha1_of(obj: Any) -> str:
    """
    ### Function: sha1_of
    Stable short sha1 of JSON-serializable object.
    """
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    """
    ### Function: write_jsonl
    Write iterable of dicts to JSONL (mkdirs included).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: str, obj: Any) -> None:
    """
    ### Function: write_json
    Write a json file with mkdirs.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def hist_lengths(
    rows: List[Dict[str, Any]], field: str, bins: List[int]
) -> Dict[str, int]:
    """
    ### Function: hist_lengths
    Whitespace-token length histogram for a field.
    """
    h = {str(b): 0 for b in bins}
    for r in rows:
        n = len((r.get(field) or "").split())
        key = str(max(b for b in bins if n >= b))
        h[key] += 1
    return h


if __name__ == "__main__":
    s = sha1_of({"a": 1})
    assert len(s) == 12
    h = hist_lengths([{"q": "a b c"}, {"q": "x"}], "q", [0, 5, 10])
    assert sum(h.values()) == 2
