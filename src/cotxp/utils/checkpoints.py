# cotxp/utils/checkpoints.py
from __future__ import annotations
import os, re, json, glob
from typing import Tuple, Optional

_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_MODELS = ("adapter_model.safetensors", "adapter_model.bin")

def _has_adapter_files(path: str) -> bool:
    cfg = os.path.join(path, _ADAPTER_CONFIG)
    return os.path.isfile(cfg) and any(os.path.isfile(os.path.join(path, f)) for f in _ADAPTER_MODELS)

def _step_from_ckpt_dir(path: str) -> int:
    m = re.search(r"(?:^|/)checkpoint-(\d+)$", os.path.normpath(path))
    return int(m.group(1)) if m else -1

def _best_from_state(run_root: str) -> Optional[str]:
    st_path = os.path.join(run_root, "trainer_state.json")
    if not os.path.isfile(st_path):
        return None
    try:
        st = json.load(open(st_path))
        best = st.get("best_model_checkpoint")
        if not best:
            return None
        best_abs = best if os.path.isabs(best) else os.path.join(run_root, best)
        return best_abs if os.path.isdir(best_abs) else None
    except Exception:
        return None

def _best_symlink(run_root: str) -> Optional[str]:
    cand = os.path.join(run_root, "best")
    if not os.path.exists(cand):
        return None
    # Resolve symlink or plain dir/file
    target = os.path.realpath(cand)
    return target if os.path.isdir(target) else None

def pick_run_and_adapter_dir(run_or_ckpt: str) -> Tuple[str, str]:
    """
    Returns (run_root, adapter_dir) for PEFT `model.load_adapter(adapter_dir)`.

    Priority:
      1) If run root has an adapter, use it.
      2) Else if 'best' symlink/dir exists and has an adapter, use it.
      3) Else if trainer_state.json's best checkpoint exists and has adapter, use it.
      4) Else use the latest checkpoint-* that has an adapter.
      5) Else raise.
    If a specific checkpoint-* path is provided and has an adapter, it's used directly.
    """
    p = os.path.abspath(run_or_ckpt)

    # If caller points directly at a checkpoint dir, prefer it if valid.
    run_root = os.path.dirname(p)
    if _has_adapter_files(p):
        return run_root, p

    # 1) Adapter saved at run root
    if _has_adapter_files(run_root):
        return run_root, run_root

    # 2) 'best' symlink/dir
    best_link = _best_symlink(run_root)
    if best_link and _has_adapter_files(best_link):
        return run_root, best_link

    # 3) trainer_state.json best
    best_state = _best_from_state(run_root)
    if best_state and _has_adapter_files(best_state):
        return run_root, best_state

    # 4) Latest checkpoint-* with adapter
    ckpts = [d for d in glob.glob(os.path.join(run_root, "checkpoint-*")) if os.path.isdir(d)]
    ckpts.sort(key=_step_from_ckpt_dir)
    for cand in reversed(ckpts):
        if _has_adapter_files(cand):
            return run_root, cand

    # 5) Nothing found
    raise FileNotFoundError(
        f"No PEFT adapter found under {run_root}. "
        f"Checked run root, 'best' link, trainer_state best, and latest checkpoints."
    )
