# cotxp/templates/prompting.py
from __future__ import annotations
from typing import List, Dict
from transformers import PreTrainedTokenizerBase


def build_user_text(
    question: str, style: str, fewshots: List[Dict[str, str]] | None
) -> str:
    """
    ### Function: build_user_text
    Render minimal | cot_hint | cot_fewshot content.
    """
    q = question.strip()
    if style == "minimal":
        return q
    if style == "cot_hint":
        return q + "\n\nPlease reason step by step before the answer."
    if style == "cot_fewshot" and fewshots:
        shots = [
            f"Q: {s['question'].strip()}\n{s.get('rationale','').strip()}\nEOR\nFinal Answer: {s['final'].strip()}"
            for s in fewshots
        ]
        return "\n\n".join(shots) + f"\n\nQ: {q}"
    return q


def apply_chat_prompt(
    tok: PreTrainedTokenizerBase, system_prompt: str, user_content: str
) -> str:
    """
    ### Function: apply_chat_prompt
    Prefer tokenizer.apply_chat_template; fallback plain.
    """
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    # only call if a template is actually set
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"System: {system_prompt}\nUser: {user_content}\nAssistant: "


def build_assistant_target(regime: str, rationale: str, final: str, R_max: int) -> str:
    """
    ### Function: build_assistant_target
    DA -> 'Final Answer'; sCoT -> rationale[:R_max] + EOR + Final Answer.
    """
    fa = f"Final Answer: {final.strip()}"
    if regime == "da":
        return fa
    words = (rationale or "").strip().split()
    if R_max > 0 and len(words) > R_max:
        words = words[-R_max:]
    rat = " ".join(words).strip()
    return (rat + "\n" if rat else "") + "EOR\n" + fa


if __name__ == "__main__":
    assert "Final Answer:" in build_assistant_target("da", "x", "12", 128)
    s = build_assistant_target("scot", "a b c d", "34", 2)
    assert s.startswith("c d") and s.endswith("34")
