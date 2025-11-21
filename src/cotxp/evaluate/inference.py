# cotxp/evaluate.py
from __future__ import annotations
import time
from typing import List, Dict, Any, Tuple
import torch

from cotxp.templates.prompting import build_user_text, apply_chat_prompt
from cotxp.data.normalize import parse_final_from_output, answers_match


def generate_answers(
    model,
    tok,
    samples: List[Dict[str, Any]],
    system_prompt: str,
    prompt_style: str,
    fewshots: List[Dict[str, str]] | None,
    max_new_tokens: int = 192,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    ### Function: generate_answers
    Run greedy/sampling decode, parse final via anchor/####/last-number.
    """
    model.eval()
    outs = []
    for ex in samples:
        user = build_user_text(ex["question"], prompt_style, fewshots or [])
        prompt = apply_chat_prompt(tok, system_prompt, user)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        t0 = time.time()
        with torch.no_grad():
            ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature or None,
                top_p=top_p if temperature > 0 else None,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        dt = (time.time() - t0) * 1000
        full = tok.decode(ids[0], skip_special_tokens=True)
        if full.startswith(prompt):
            full = full[len(prompt) :].lstrip()
        span, norm = parse_final_from_output(full)
        outs.append(
            {
                "id": ex["id"],
                "question": ex["question"],
                "gold_norm": ex["final_norm"],
                "pred_raw": full,
                "pred_span": span,
                "pred_norm": norm,
                "is_correct": int(norm != "" and answers_match(norm, ex["final_norm"])),
                "decode_ms": dt,
            }
        )
    return outs


def em_from_outputs(rows: List[Dict[str, Any]]) -> Tuple[float, int, int]:
    """
    ### Function: em_from_outputs
    Return (EM, n, parsed_count).
    """
    n = len(rows)
    parsed = sum(1 for r in rows if r["pred_norm"] != "")
    correct = sum(r["is_correct"] for r in rows)
    return (correct / max(1, n), n, parsed)


# --- quick tests ---
if __name__ == "__main__":
    r = [
        {"pred_norm": "12", "gold_norm": "12", "is_correct": 1},
        {"pred_norm": "", "gold_norm": "5", "is_correct": 0},
    ]
    em, n, parsed = em_from_outputs(r)
    assert em == 0.5 and n == 2 and parsed == 1
