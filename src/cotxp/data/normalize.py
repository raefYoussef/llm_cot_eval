# cotxp/data/normalize.py
from __future__ import annotations
import math
import re
from typing import Tuple, Optional

_NUM = re.compile(r"[+-]?(?:\d+(?:,\d{3})+|\d+)(?:\.\d+)?")
_FRAC = re.compile(r"^\s*([+-]?\d+)\s*/\s*([+-]?\d+)\s*$")
_MIX = re.compile(r"^\s*([+-]?\d+)\s+(\d+)\s*/\s*(\d+)\s*$")
_PAREN_TRAIL = re.compile(r"\s*\(([^)]+)\)\s*$")


def _canon_decimal(s: str) -> str:
    """
    ### Function: _canon_decimal
    Normalize decimals and integers (strip commas/zeros, fix leading .).
    """
    s = s.replace(",", "").strip().lower()
    if s.startswith("."):
        s = "0" + s
    if s.startswith("-."):
        s = s.replace("-.", "-0.", 1)
    m = re.fullmatch(r"([+-]?)(\d+)\.(\d+)", s)
    if m:
        sign, a, b = m.groups()
        a = a.lstrip("0") or "0"
        b = b.rstrip("0")
        return sign + (a if b == "" else a + "." + b)
    m = re.fullmatch(r"([+-]?)(\d+)", s)
    if m:
        sign, a = m.groups()
        a = a.lstrip("0") or "0"
        return sign + a
    return s


def _strip_trailing_parenthetical_hint(s: str) -> tuple[str, str | None]:
    """
    Remove a trailing parenthetical like '3 (apples)' -> '3'.
    Only strips if the parenthetical has no digits or '%' (i.e., it's a unit/noun, not part of a number).
    Returns (clean_text, hint) where hint is the removed text or None.
    """
    m = _PAREN_TRAIL.search(s)
    if not m:
        return s, None
    hint = m.group(1).strip()
    if any(c.isdigit() for c in hint) or "%" in hint:
        return s, None  # keep things like '(1/2)' or '(% change)'
    return _PAREN_TRAIL.sub("", s).strip(), hint


def normalize_answer_text(ans: str) -> str:
    """
    ### Function: normalize_answer_text
    Canonicalize int/dec/fraction and map 'percent' -> '%'.
    """
    s = re.sub(r"^\s*(about|approximately|around)\s+", "", ans.strip(), flags=re.I)
    s = s.replace("$", "").lower().replace("percentage", "%").replace(" percent", "%")

    # drop trailing non-numeric parenthetical hints
    s, _ = _strip_trailing_parenthetical_hint(s)

    m = _MIX.match(s)
    if m:
        x, y, z = int(m[1]), int(m[2]), int(m[3])
        sign = -1 if x < 0 else 1
        num, den = sign * (abs(x) * abs(z) + y), abs(z)
        g = math.gcd(abs(num), den)
        return f"{num//g}/{den//g}"
    m = _FRAC.match(s)
    if m:
        a, b = int(m[1]), int(m[2])
        if b == 0:
            return s
        g = math.gcd(abs(a), abs(b))
        a //= g
        b //= g
        if b < 0:
            a, b = -a, -b
        return f"{a}/{b}"
    s = _canon_decimal(s)
    if s in ("-0", "-0.0"):
        s = "0"
    return s


def _to_num(x: str) -> Optional[float]:
    """
    ### Function: _to_num
    Convert canonical text to float if possible.
    """
    m = _FRAC.match(x.strip())
    if m:
        p, q = int(m[1]), int(m[2])
        return None if q == 0 else p / q
    try:
        return float(x)
    except:
        return None


def numeric_equal(a: str, b: str) -> bool:
    """
    ### Function: numeric_equal
    Compare with tolerance for decimals.
    """
    na, nb = _to_num(a), _to_num(b)
    if na is None or nb is None:
        return False
    if a.isdigit() and b.isdigit():
        return na == nb
    tol = 1e-6 * max(1.0, abs(nb))
    return abs(na - nb) <= tol


def answers_match(pred_norm: str, gold_norm: str) -> bool:
    """
    ### Function: answers_match
    Exact or numeric-equivalent; respects % if both have it.
    """
    if pred_norm == gold_norm:
        return True
    if numeric_equal(pred_norm.rstrip("%"), gold_norm.rstrip("%")):
        return (pred_norm.endswith("%") == gold_norm.endswith("%")) or not (
            pred_norm.endswith("%") or gold_norm.endswith("%")
        )
    return False


def parse_final_from_output(text: str) -> Tuple[str, str]:
    """
    Priority:
      1) After (case-insensitive) 'Final Answer' on the same line or next non-empty line
      2) After the last '####' line that has content
      3) Fallback: last number in the text
    Returns (raw_span, normalized_span). Empty strings if nothing found.
    """
    t = text.strip()
    tl = t.lower()

    # Handle 'Final Answer' – use last occurrence, not first
    anchor_re = re.compile(r"final\s*answer\s*:?\s*", flags=re.I)
    matches = list(anchor_re.finditer(t))
    if matches:
        m = matches[-1]   # take the last match
        tail = t[m.end():]
        # same-line content up to newline
        first_line_end = tail.find("\n")
        same_line = (tail if first_line_end == -1 else tail[:first_line_end]).strip()
        if same_line:
            span = same_line
            return span, normalize_answer_text(span)
        # otherwise, scan following non-empty lines
        lines = [ln.strip() for ln in tail.splitlines()]
        for ln in lines:
            if ln:
                span = ln
                return span, normalize_answer_text(span)
        # if absolutely nothing after anchor, continue to other heuristics

    # Handle last '#### <answer>' line with content
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.lstrip().startswith("####"):
            span = ln.lstrip()[4:].strip()
            if span:
                return span, normalize_answer_text(span)

    # Fallback: last number in the whole text
    mnums = list(_NUM.finditer(t))
    if mnums:
        span = mnums[-1].group(0).replace(",", "")
        return span, normalize_answer_text(span)

    return "", ""


if __name__ == "__main__":
    assert normalize_answer_text("03.500") == "3.5"
    assert normalize_answer_text("1 1/2") == "3/2"
    assert numeric_equal("0.5", "1/2")
    assert answers_match("50%", "50%")
    s, n = parse_final_from_output("… Final Answer: 12\nthanks")
    assert n == "12"
