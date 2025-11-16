# cotxp/data/adapters/asdiv.py
from __future__ import annotations
from typing import Dict, Any

from cotxp.data.normalize import normalize_answer_text
from cotxp.data.utils import pick_field


def extract_asdiv_fields(ex: Dict[str, Any]) -> Dict[str, Any]:
    """
    ### Function: extract_asdiv_fields
    Map fields; rationale empty; capture 'formula' if present.
    """
    q = pick_field(ex, ["question"])
    body = pick_field(ex, ["body"])
    q_full = (body + " " + q).strip() if body or q else q
    final = pick_field(ex, ["answer"])
    formula = pick_field(ex, ["formula"])
    id = pick_field(ex, ["ID", "id"])
    return {
        "id": id,
        "dataset": "asdiv",
        "question": q_full,
        "rationale": "",
        "final": final,
        "final_norm": normalize_answer_text(final) if final else "",
        "formula_expr": formula if formula else None,
        "formula_source": "asdiv:formula" if formula else None,
    }


if __name__ == "__main__":
    ex = {"question": "3+4?", "ans": "7", "formula": "3+4"}
    out = extract_asdiv_fields(ex)
    assert out["final_norm"] == "7" and out["formula_expr"] == "3+4"
