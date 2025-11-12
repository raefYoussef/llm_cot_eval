"""
Model/Tokenizer loader with optional 4-bit quantization and LoRA.

- Easily swap base models (Qwen2.5, Llama 3.x, Mistral, OLMo).
- Adds project special tokens: <Q>, <R>, <A>, <EOR>.
- Optional BitsAndBytes 4-bit (Linux/CUDA) + BF16 compute.
- Optional PEFT LoRA wrapping with family-aware target modules.
- Trusts remote code by default (needed for Qwen).

Requires:
  transformers>=4.44, peft>=0.12, accelerate, sentencepiece, tokenizers>=0.19
  bitsandbytes>=0.43 (only if using 4-bit on Linux/CUDA)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple, Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from transformers import BitsAndBytesConfig  # optional; only used if 4-bit
except Exception:  # pragma: no cover
    BitsAndBytesConfig = None  # type: ignore

from peft import LoraConfig, get_peft_model
try:
    from peft import prepare_model_for_kbit_training
except Exception:  # pragma: no cover
    prepare_model_for_kbit_training = None  # type: ignore


# ──────────────────────────────────────────────────────────────────────────────
# Special tokens (project-wide)
# ──────────────────────────────────────────────────────────────────────────────

PROJECT_SPECIAL_TOKENS: List[str] = ["<Q>", "<R>", "<A>", "<EOR>"]


# ──────────────────────────────────────────────────────────────────────────────
# Config containers
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class QuantConfig:
    """Config for optional 4-bit quantization."""
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"  # "bfloat16" | "float16" | "float32"


@dataclass
class LoRAConfigLite:
    """Config for LoRA."""
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: Optional[List[str]] = None  # if None, guessed from model family


# ──────────────────────────────────────────────────────────────────────────────
# Small helpers (≤20 lines each)
# ──────────────────────────────────────────────────────────────────────────────

def select_dtype() -> torch.dtype:
    """Pick an appropriate dtype based on device capabilities."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        # MPS prefers float16 for memory; fall back if needed
        return torch.float16
    return torch.float32


def build_bnb_config(q: QuantConfig) -> Optional[BitsAndBytesConfig]:
    """Create BitsAndBytesConfig if 4-bit is requested and available."""
    if not q.load_in_4bit:
        return None
    if BitsAndBytesConfig is None:
        raise RuntimeError("bitsandbytes not available; disable 4-bit or install it.")
    if not torch.cuda.is_available():
        raise RuntimeError("4-bit quantization requires CUDA. Disable on macOS/MPS.")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=q.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=getattr(torch, q.bnb_4bit_compute_dtype, torch.bfloat16),
    )


def ensure_pad_token(tok) -> None:
    """Guarantee tokenizer has a pad token (fallback to eos if missing)."""
    if getattr(tok, "pad_token", None) is None:
        tok.pad_token = tok.eos_token


def add_special_tokens(tok, extra: Iterable[str]) -> int:
    """Add additional special tokens; return how many were added."""
    new_tokens = [t for t in extra if t not in tok.get_vocab()]
    if not new_tokens:
        return 0
    tok.add_special_tokens({"additional_special_tokens": list(extra)})
    return len(new_tokens)


def guess_lora_targets(model) -> List[str]:
    """
    Heuristic target modules by model family.
    Works for Qwen/Llama/Mistral/OLMo-style names.
    """
    family = getattr(getattr(model, "config", None), "model_type", "") or ""
    family = family.lower()
    common = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if any(k in family for k in ["llama", "mistral"]):
        return common
    if "qwen" in family:
        return common
    if "olmo" in family or "olmo2" in family:
        return common
    # Fallback: scan named modules for *_proj patterns (cheap heuristic)
    found = set()
    for name, _ in model.named_modules():
        if name.endswith(("_proj", ".proj")):
            base = name.split(".")[-1]
            if base not in found:
                found.add(base)
    return list(found) or common


def count_trainable_params(model) -> int:
    """Return number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ──────────────────────────────────────────────────────────────────────────────
# Main load/wrap functions (≤20 lines each)
# ──────────────────────────────────────────────────────────────────────────────

def load_tokenizer(
    model_id: str,
    add_proj_specials: bool = True,
    trust_remote_code: bool = True,
):
    """Load tokenizer and optionally add project special tokens."""
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=trust_remote_code)
    ensure_pad_token(tok)
    if add_proj_specials:
        add_special_tokens(tok, PROJECT_SPECIAL_TOKENS)
    return tok


def load_base_model(
    model_id: str,
    device_map: str | Dict[str, int] = "auto",
    torch_dtype_opt: Optional[torch.dtype] = None,
    quant: Optional[QuantConfig] = None,
    trust_remote_code: bool = True,
):
    """Load base Causal LM with optional 4-bit quantization."""
    bnb_cfg = build_bnb_config(quant or QuantConfig(load_in_4bit=False))
    torch_dtype = torch_dtype_opt or select_dtype()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map=device_map,
        torch_dtype=torch_dtype,
        quantization_config=bnb_cfg,
        trust_remote_code=trust_remote_code,
    )
    return model


def resize_embeddings_if_needed(model, tok) -> None:
    """Resize embeddings when special tokens were added."""
    model.resize_token_embeddings(len(tok))


def apply_lora(
    model,
    lora: Optional[LoRAConfigLite] = None,
) -> Any:
    """Wrap model with PEFT LoRA; auto-prepare if k-bit."""
    if not lora:
        return model
    targets = lora.target_modules or guess_lora_targets(model)
    lc = LoraConfig(
        r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=targets,
    )
    is_kbit = bool(getattr(model, "is_loaded_in_4bit", False))
    if is_kbit and prepare_model_for_kbit_training is not None:
        model = prepare_model_for_kbit_training(model)
    return get_peft_model(model, lc)


def load_model_and_tokenizer(
    model_id: str,
    device_map: str | Dict[str, int] = "auto",
    quant: Optional[QuantConfig] = None,
    lora: Optional[LoRAConfigLite] = None,
    add_proj_specials: bool = True,
    trust_remote_code: bool = True,
) -> Tuple[Any, Any]:
    """
    One-call convenience:
      - tokenizer (+ special tokens, pad),
      - base model (quantized or not),
      - resize embeddings,
      - optional LoRA wrap.
    """
    tok = load_tokenizer(model_id, add_proj_specials=add_proj_specials, trust_remote_code=trust_remote_code)
    model = load_base_model(model_id, device_map=device_map, quant=quant, trust_remote_code=trust_remote_code)
    resize_embeddings_if_needed(model, tok)
    model = apply_lora(model, lora=lora)
    return model, tok


# ──────────────────────────────────────────────────────────────────────────────
# Lightweight sanity checks (pure-function asserts)
# ──────────────────────────────────────────────────────────────────────────────

def _fake_config(model_type: str):
    class C:  # minimal stub
        def __init__(self, mt): self.model_type = mt
    class M:
        def __init__(self, mt): self.config = C(mt)
        def named_modules(self): return iter(())
    return M(model_type)

# basic tests for helpers (won't download weights)
if __name__ == "__main__":
    # select_dtype returns a torch.dtype
    dt = select_dtype()
    assert isinstance(dt, torch.dtype), "select_dtype must return a torch.dtype"

    # special tokens are present and unique
    assert set(PROJECT_SPECIAL_TOKENS) == {"<Q>", "<R>", "<A>", "<EOR>"}
    assert len(PROJECT_SPECIAL_TOKENS) == len(set(PROJECT_SPECIAL_TOKENS))

    # guess_lora_targets family heuristics
    assert "q_proj" in guess_lora_targets(_fake_config("qwen"))
    assert "q_proj" in guess_lora_targets(_fake_config("llama"))
    assert isinstance(guess_lora_targets(_fake_config("unknown")), list)

    # build_bnb_config behavior when 4-bit disabled
    qb = build_bnb_config(QuantConfig(load_in_4bit=False))
    assert qb is None, "No BitsAndBytesConfig when 4-bit is disabled"

    print("load.py helper checks passed.")
