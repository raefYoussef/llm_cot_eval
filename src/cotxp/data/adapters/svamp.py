# cotxp/data/adapters/svamp.py
from __future__ import annotations
from typing import Dict, Any

from cotxp.data.normalize import normalize_answer_text


def assemble_question(ex: Dict[str, Any]) -> str:
    """
    ### Function: assemble_question
    Prefer 'question_concat'; else 'Body + question/Question'; else 'question'.
    """
    qc = ex.get("question_concat")
    if qc:
        return qc.strip()
    body = (ex.get("Body") or "").strip()
    q = (ex.get("question") or ex.get("Question") or "").strip()
    q_full = (body + " " + q).strip() if body or q else q
    return q_full


def extract_svamp_fields(ex: Dict[str, Any]) -> Dict[str, Any]:
    """
    ### Function: extract_svamp_fields
    Map fields; rationale is empty; capture Equation as formula.
    """
    final = (ex.get("answer") or ex.get("Answer") or ex.get("Ans") or "").strip()
    return {
        "id": ex.get("ID") or ex.get("id"),
        "dataset": "svamp",
        "question": assemble_question(ex),
        "rationale": "",
        "final": final,
        "final_norm": normalize_answer_text(final) if final else "",
        "formula_expr": (ex.get("Equation") or None),
        "formula_source": "svamp:Equation" if ex.get("Equation") else None,
    }


if __name__ == "__main__":
    ex = {
        "Body": "Tom has 3.",
        "question": "He buys 2. How many?",
        "answer": "5",
        "Equation": "3+2",
    }
    out = extract_svamp_fields(ex)
    assert out["final_norm"] == "5" and out["formula_expr"] == "3+2"
