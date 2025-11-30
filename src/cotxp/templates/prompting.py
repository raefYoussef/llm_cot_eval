# cotxp/templates/prompting.py
from __future__ import annotations
from typing import List, Dict
from transformers import PreTrainedTokenizerBase

# callers can override with config["data"]["parsing"]["answer_anchor"]
DEFAULT_ANSWER_ANCHOR = "Final Answer:"


def build_user_text(
    question: str,
    style: str,
    fewshots: List[Dict[str, str]] | None,
    answer_anchor: str = DEFAULT_ANSWER_ANCHOR,
    hint_text: str | None = None,
) -> str:
    """
    ### Function: build_user_text
    Render minimal | cot_hint | cot_fewshot content.
    """
    q = question.strip()
    if style == "minimal":
        return q

    if style == "cot_hint":
        # Fall back to a sane default if config didn't provide one
        hint = (
            hint_text
            or "Show your reasoning, then end with a line `Final Answer: <numeric answer>`."
        )
        return f"{q}\n\n{hint}"

    if style == "cot_fewshot" and fewshots:
        shots = [
            (
                f"Q: {s['question'].strip()}\n"
                f"{s.get('rationale','').strip()}\n"
                f"EOR\n"
                f"{answer_anchor} {s['final'].strip()}"
            )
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


def build_assistant_target(
    regime: str,
    rationale: str,
    final: str,
    R_max: int,
    answer_anchor: str = DEFAULT_ANSWER_ANCHOR,
) -> str:
    """
    ### Function: build_assistant_target
    DA -> answer_anchor + final; sCoT -> rationale[:R_max] + EOR + answer_anchor + final.
    """
    fa = f"{answer_anchor} {final.strip()}"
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
