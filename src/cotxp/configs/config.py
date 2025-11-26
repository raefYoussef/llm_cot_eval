# cotxp/configs/config.py
from __future__ import annotations
import os, json, time, yaml, hashlib
from typing import Any, Dict, List, Union


def _expand_path(p: str) -> str:
    """
    ### Function: _expand_path
    Expand ~ and env vars in a path.
    """
    return os.path.abspath(os.path.expandvars(os.path.expanduser(p)))


def load_config(path: str) -> Dict[str, Any]:
    """
    ### Function: load_config
    Load YAML config as dict; expand common path fields.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # expand common paths
    pr = cfg.get("paths", {})
    for k in ("data_root", "hf_cache", "run_root"):
        if k in pr:
            pr[k] = _expand_path(pr[k])
    cfg["paths"] = pr
    return cfg


def config_hash(cfg: Dict[str, Any]) -> str:
    """
    ### Function: config_hash
    Stable short SHA1 for the loaded config.
    """
    s = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def make_run_dir(cfg: Dict[str, Any]) -> str:
    """
    ### Function: make_run_dir
    Create a timestamped run directory under run_root.
    """
    run_root = cfg["paths"]["run_root"]
    exp = cfg["experiment_id"]
    seed = cfg.get("seed", 0)
    # ts = time.strftime("%Y%m%d-%H%M%S")
    # run_dir = os.path.join(run_root, f"{exp}_seed{seed}_{ts}")
    run_dir = os.path.join(run_root, f"{exp}_seed_{seed}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def write_frozen_config(run_dir: str, cfg: Dict[str, Any]) -> None:
    """
    ### Function: write_frozen_config
    Save an immutable copy of the config used for this run.
    """
    with open(os.path.join(run_dir, "config.frozen.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def set_env(cfg: Dict[str, Any]) -> None:
    """
    ### Function: set_env
    Apply environment-level config (HF cache, CUDA flags).
    """
    if "hf_cache" in cfg.get("paths", {}):
        os.environ["HF_HOME"] = cfg["paths"]["hf_cache"]
    if cfg.get("compute", {}).get("torch_deterministic", False):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def set_visible_devices(devices: Union[str, List[int], None]) -> None:
    """Set CUDA_VISIBLE_DEVICES to limit GPU devices seen by torch."""
    if devices is None: 
        return
    if isinstance(devices, str):
        os.environ["CUDA_VISIBLE_DEVICES"] = devices
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, devices))



def resolve_device_map(mode: str | None):
    # mode can be "auto", "cpu", or None (default single-GPU)
    if mode == "auto":
        return "auto"
    if mode == "cpu":
        return {"": "cpu"}
    return {"": 0}  # single visible GPU


