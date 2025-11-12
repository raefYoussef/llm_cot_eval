"""
Datasets & formatting for DA vs CoT on GSM8K, SVAMP, ASDiv.

- Training: GSM8K → SFT 'text' field for DA or CoT.
- Evaluation: GSM8K(test), SVAMP, ASDiv → 'prompt' + 'gold' (final answer only).
- Robust field extraction with light heuristics (case-insensitive).
- No model/tok dependencies; emits strings using project special tokens.

Requires:
  datasets>=2.19, pyarrow, fsspec
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Optional, Iterable
from dataclasses import dataclass
from datasets import load_dataset, DatasetDict, Dataset
import re
import random

# ──────────────────────────────────────────────────────────────────────────────
# Project special tokens (keep in sync with tokenizer setup)
# ──────────────────────────────────────────────────────────────────────────────
SPECIAL = {"Q": "<Q>", "R": "<R>", "A": "<A>", "EOR": "<EOR>"}


# ──────────────────────────────────────────────────────────────────────────────
# Utilities (≤20 lines each)
# ──────────────────────────────────────────────────────────────────────────────

def _choose_key(d: Dict, candidates: Iterable[str]) -> Optional[str]:
    """Pick the first present key from candidates (case-insensitive)."""
    lower = {k.lower(): k for k in d.keys()}
    for c in candidates:
        if c in d:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def _normalize_space(s: str) -> str:
    """Collapse whitespace; strip ends."""
    return " ".join(s.strip().split())


def _cap_tokens(text: str, max_tokens: Optional[int]) -> str:
    """Simple whitespace-token cap for rationales (approx)."""
    if not max_tokens:
        return text
    toks = text.split()
    return " ".join(toks[:max_tokens])


# ──────────────────────────────────────────────────────────────────────────────
# Formatting (≤20 lines each)
# ──────────────────────────────────────────────────────────────────────────────

def format_da(question: str, final: str) -> str:
    """
    # format_da — Direct-Answer target

    Returns a single SFT string with only the final answer.

    Args:
        question: Problem text.
        final: Final answer text/number.
    """
    return f"{SPECIAL['Q']} {question}\n{SPECIAL['A']} {final}".strip()


def format_cot(question: str, rationale: str, final: str, r_cap: Optional[int] = None) -> str:
    """
    # format_cot — CoT target

    Returns rationale + <EOR> + final answer. Optionally caps rationale tokens.

    Args:
        question: Problem text.
        rationale: Worked solution text.
        final: Final answer text/number.
        r_cap: Optional whitespace-token cap for rationale.
    """
    rationale_c = _cap_tokens(rationale, r_cap)
    return (
        f"{SPECIAL['Q']} {question}\n"
        f"{SPECIAL['R']} {rationale_c}\n"
        f"{SPECIAL['EOR']}\n"
        f"{SPECIAL['A']} {final}"
    ).strip()


# ──────────────────────────────────────────────────────────────────────────────
# GSM8K parsing helpers (≤20 lines each)
# ──────────────────────────────────────────────────────────────────────────────

_HASH = re.compile(r"####\s*(.+)\s*$", re.DOTALL)

def split_gsm8k_answer(block: str) -> Tuple[str, str]:
    """
    # split_gsm8k_answer — rationale & final from GSM8K 'answer' field

    Extract everything before the last '####' as rationale, after as final.
    Falls back to (block, block) if pattern not found.
    """
    m = _HASH.search(block)
    if not m:
        return block.strip(), block.strip()
    final = m.group(1).strip()
    rationale = block[: m.start()].strip()
    return rationale, final


# ──────────────────────────────────────────────────────────────────────────────
# Loading raw datasets (≤20 lines each)
# ──────────────────────────────────────────────────────────────────────────────

def _load_gsm8k() -> DatasetDict:
    """
    # _load_gsm8k — HF load (tries canonical first)

    Returns: DatasetDict with 'train' and 'test'.
    """
    try:
        return load_dataset("openai/gsm8k", "main")
    except Exception:
        return load_dataset("gsm8k", "main")


def _load_svamp() -> Dataset:
    """
    # _load_svamp — HF load with fallbacks

    Returns: Dataset (treat as test-only).
    Notes: Field names vary across mirrors; we extract heuristically.
    """
    for dsid in [
        "svamp",                 # if present
        "Chillee/svamp",         # common mirror
        "GokulNC/SVAMP",         # another mirror
    ]:
        try:
            ds = load_dataset(dsid)
            # Prefer a split named 'test' or single 'train' style set
            if isinstance(ds, DatasetDict):
                for split in ["test", "validation", "train"]:
                    if split in ds:
                        return ds[split]
            else:
                return ds  # type: ignore
        except Exception:
            continue
    raise RuntimeError("Could not load SVAMP from known HF IDs. Please provide dataset ID.")


def _load_asdiv() -> Dataset:
    """
    # _load_asdiv — HF load with fallbacks

    Returns: Dataset (treat as test-only).
    """
    for dsid in [
        "asdiv",                 # if present
        "Chillee/asdiv",         # mirror
        "wenhu/ASDiv",           # mirror used in many repos
    ]:
        try:
            ds = load_dataset(dsid)
            if isinstance(ds, DatasetDict):
                for split in ["test", "validation", "train"]:
                    if split in ds:
                        return ds[split]
            else:
                return ds  # type: ignore
        except Exception:
            continue
    raise RuntimeError("Could not load ASDiv from known HF IDs. Please provide dataset ID.")


# ──────────────────────────────────────────────────────────────────────────────
# Public builders (≤20 lines each)
# ──────────────────────────────────────────────────────────────────────────────

def build_gsm8k_sft(mode: str, dev_frac: float = 0.1, seed: int = 42, r_cap: Optional[int] = 256) -> DatasetDict:
    """
    # build_gsm8k_sft — GSM8K → SFT text for DA/CoT

    Args:
        mode: 'da' or 'cot'
        dev_frac: fraction of train to hold out as validation
        seed: split seed
        r_cap: rationale token cap for CoT (None to disable)

    Returns:
        DatasetDict with splits {train, validation} and a single 'text' column.
    """
    assert mode in {"da", "cot"}, "mode must be 'da' or 'cot'"
    raw = _load_gsm8k()
    split = raw["train"].train_test_split(test_size=dev_frac, seed=seed)
    train, dev = split["train"], split["test"]

    def map_da(ex):
        q_key = _choose_key(ex, ["question"])
        a_key = _choose_key(ex, ["answer"])
        q = ex[q_key].strip()
        rat, fin = split_gsm8k_answer(ex[a_key])
        return {"text": format_da(q, fin)}

    def map_cot(ex):
        q_key = _choose_key(ex, ["question"])
        a_key = _choose_key(ex, ["answer"])
        q = ex[q_key].strip()
        rat, fin = split_gsm8k_answer(ex[a_key])
        return {"text": format_cot(q, rat, fin, r_cap=r_cap)}

    mapper = map_da if mode == "da" else map_cot
    return DatasetDict({
        "train": train.map(mapper, remove_columns=train.column_names),
        "validation": dev.map(mapper, remove_columns=dev.column_names),
    })


def build_eval_gsm8k_test(mode: str) -> Dataset:
    """
    # build_eval_gsm8k_test — prompts + gold for GSM8K test

    Returns:
        Dataset with columns: {'prompt', 'gold'} for EM scoring.
    """
    assert mode in {"da", "cot"}, "mode must be 'da' or 'cot'"
    raw = _load_gsm8k()["test"]

    def map_ex(ex):
        q_key = _choose_key(ex, ["question"])
        a_key = _choose_key(ex, ["answer"])
        q = ex[q_key].strip()
        rat, fin = split_gsm8k_answer(ex[a_key])
        prompt = (
            f"{SPECIAL['Q']} {q}\n"
            if mode == "da"
            else f"{SPECIAL['Q']} {q}\n{SPECIAL['R']} Let's think step by step.\n"
        )
        return {"prompt": prompt.strip(), "gold": fin}

    return raw.map(map_ex, remove_columns=raw.column_names)


def build_eval_svamp(mode: str) -> Dataset:
    """
    # build_eval_svamp — prompts + gold for SVAMP (test-only)

    Heuristics:
      - Look for question in any of: ['question', 'Question', 'problem', 'Body', 'body']
      - Look for answer in any of: ['answer', 'Answer', 'ans', 'final_answer']

    Returns:
        Dataset with {'prompt','gold'}.
    """
    assert mode in {"da", "cot"}
    raw = _load_svamp()

    def map_ex(ex):
        qk = _choose_key(ex, ["question", "Question", "problem", "Body", "body"])
        ak = _choose_key(ex, ["answer", "Answer", "ans", "final_answer"])
        if not qk or not ak:
            raise KeyError(f"SVAMP field missing in example keys: {list(ex.keys())}")
        q = ex[qk]
        gold = str(ex[ak]).strip()
        prompt = (
            f"{SPECIAL['Q']} {q}\n"
            if mode == "da"
            else f"{SPECIAL['Q']} {q}\n{SPECIAL['R']} Let's think step by step.\n"
        )
        return {"prompt": prompt.strip(), "gold": gold}

    return raw.map(map_ex, remove_columns=raw.column_names)


def build_eval_asdiv(mode: str) -> Dataset:
    """
    # build_eval_asdiv — prompts + gold for ASDiv (test-only)

    Heuristics:
      - Question in ['question', 'Problem', 'problem', 'Body', 'body', 'text']
      - Answer in ['answer', 'ans', 'final_answer']

    Returns:
        Dataset with {'prompt','gold'}.
    """
    assert mode in {"da", "cot"}
    raw = _load_asdiv()

    def map_ex(ex):
        qk = _choose_key(ex, ["question", "Problem", "problem", "Body", "body", "text"])
        ak = _choose_key(ex, ["answer", "ans", "final_answer"])
        if not qk or not ak:
            raise KeyError(f"ASDiv field missing in example keys: {list(ex.keys())}")
        q = ex[qk]
        gold = str(ex[ak]).strip()
        prompt = (
            f"{SPECIAL['Q']} {q}\n"
            if mode == "da"
            else f"{SPECIAL['Q']} {q}\n{SPECIAL['R']} Let's think step by step.\n"
        )
        return {"prompt": prompt.strip(), "gold": gold}

    return raw.map(map_ex, remove_columns=raw.column_names)


# ──────────────────────────────────────────────────────────────────────────────
# Minimal inline tests (safe, no network). Networked tests should be separate.
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # formatters
    da = format_da("2+2=?", "4")
    assert "<Q>" in da and "<A>" in da and "4" in da

    cot = format_cot("2+2=?", "Add 2 and 2 to get 4.", "4", r_cap=3)
    assert "<R>" in cot and "<EOR>" in cot and "<A>" in cot
    # r_cap trims rationale tokens (approx)
    assert len(cot.split()) >= 6

    # GSM8K split helper
    rat, fin = split_gsm8k_answer("Compute.\n#### 42")
    assert fin == "42" and "Compute" in rat
    rat2, fin2 = split_gsm8k_answer("No marker")
    assert rat2 == "No marker" and fin2 == "No marker"

    print("datasets.py local checks passed (networked loads are tested separately).")
