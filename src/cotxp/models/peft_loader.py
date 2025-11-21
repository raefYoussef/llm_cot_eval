# cotxp/peft_loader.py
from __future__ import annotations
from typing import List
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_tokenizer(model_id: str, cache_dir=None, local_only: bool = False):
    """
    ### Function: load_tokenizer
    Load tokenizer and ensure pad_token == eos_token if missing.
    """
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=local_only, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(model_id: str, method: str, device_map="auto", torch_dtype=None, cache_dir=None, local_only: bool = False,):
    torch_dtype = torch_dtype or (torch.bfloat16 if torch.cuda.is_available() else torch.float32)

    if method.lower() == "qlora":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            quantization_config=bnb_cfg,
            device_map=device_map,
            low_cpu_mem_usage=True,
        )
        return prepare_model_for_kbit_training(model)

    common = dict(trust_remote_code=True, device_map=device_map, low_cpu_mem_usage=True, cache_dir=cache_dir, local_files_only=local_only)
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype, **common)
    except TypeError:  # older transformers
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, **common)


def apply_lora(
    model,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: List[str] = None,
):
    """
    ### Function: apply_lora
    Wrap model with PEFT LoRA adapters for CAUSAL_LM.
    """
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules or TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, cfg)


# --- entrypoint ---
if __name__ == "__main__":
    pass
