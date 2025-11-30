# cotxp/eval/sweep_eval.py
from __future__ import annotations
import os
import csv
import json
import argparse
from typing import List, Dict, Any, Optional

import torch

from cotxp.configs.config import load_config
from cotxp.evaluate.eval import run_eval


def _resolve_run_dir(run_root: str, experiment_id: str) -> str:
    """
    Prefer exact match; else pick the most recent dir that starts with experiment_id.
    """
    exact = os.path.join(run_root, experiment_id)
    if os.path.isdir(exact):
        return exact

    if not os.path.isdir(run_root):
        raise FileNotFoundError(f"Run root {run_root} does not exist")

    cands = [
        os.path.join(run_root, d)
        for d in os.listdir(run_root)
        if d.startswith(experiment_id)
    ]
    if not cands:
        raise FileNotFoundError(f"No run dir for {experiment_id} under {run_root}")
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def _parse_bool_field(val: Optional[str]) -> Optional[bool]:
    """
    Parse a boolean-like CSV field. Returns True/False or None if empty.
    """
    if val is None:
        return None
    s = val.strip().lower()
    if s == "":
        return None
    if s in ("1", "true", "yes", "y"):
        return True
    if s in ("0", "false", "no", "n"):
        return False
    # If it's something weird, just return None and let config decide
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        required=True,
        help="CSV with columns: experiment_id,config_path[,eval_tag,style,fewshot_file,split,max_new,use_adapter]",
    )
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("--default-split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--results-csv", required=True)
    ap.add_argument("--loss-only", action="store_true")
    ap.add_argument("--em", action="store_true")
    ap.add_argument("--default-max-new", type=int, default=None)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest)))
    out_rows: List[Dict[str, Any]] = []

    for r in rows:
        exp = r["experiment_id"].strip()
        cfg_path = r["config_path"].strip()

        eval_tag = (r.get("eval_tag") or "").strip() or None
        style_override = (r.get("style") or "").strip() or None
        fewshot_file = (r.get("fewshot_file") or "").strip() or None
        split = (r.get("split") or "").strip() or args.default_split

        max_new_raw = r.get("max_new")
        max_new_tokens = (
            int(max_new_raw) if max_new_raw not in (None, "") else args.default_max_new
        )

        # Optional per-row control over adapter usage
        use_adapter_field = r.get("use_adapter")
        use_adapter = _parse_bool_field(use_adapter_field)

        print(f"\n=========== {exp} [{eval_tag or 'sweep'}] ===========")
        run_dir = _resolve_run_dir(args.run_root, exp)
        cfg = load_config(cfg_path)

        # Determine adapter usage: row override > config > default True
        cfg_use_adapter = cfg.get("inference", {}).get("use_adapter", True)
        if use_adapter is not None:
            cfg_use_adapter = use_adapter

        # Where to store per-run eval outputs
        tag = eval_tag or "sweep"
        save_dir = os.path.join(run_dir, "eval", f"{split}-{tag}")

        summary = run_eval(
            cfg,
            run_dir,
            split,
            loss_only=args.loss_only,
            em=args.em,
            limit=args.limit,
            max_new=max_new_tokens,
            style_override=style_override,
            fewshot_file_override=fewshot_file or None,
            eval_tag=eval_tag,
            use_adapter=cfg_use_adapter,
            device_map={"": 0},
            out_dir=save_dir,
        )

        # Base metadata for this row
        result: Dict[str, Any] = {
            "experiment_id": exp,
            "eval_tag": eval_tag,
            "run_dir": run_dir,
            "config_path": cfg_path,
            "split": split,
            "style_override": style_override,
            "fewshot_file": fewshot_file,
            "max_new_tokens": max_new_tokens,
            "use_adapter": cfg_use_adapter,
        }

        # Loss-only metrics (if present)
        if "loss_eval" in summary:
            m = summary["loss_eval"]
            result.update(
                {
                    "eval_loss": m["eval_loss"],
                    "ppl": m["eval_ppl"],
                    "count_loss": m["count"],
                    "runtime_sec_loss": m["runtime_sec"],
                }
            )

        # EM / generative metrics (if present)
        if "em_eval" in summary:
            m2 = summary["em_eval"]
            result.update(
                {
                    "em": m2["em"],
                    "avg_tokens_out": m2["avg_tokens_out"],
                    "avg_latency_ms": m2["avg_latency_ms"],
                    "truncation_rate": m2["truncation_rate"],
                    "count_em": m2["count"],
                    "decode_max_new_tokens": m2["decode_max_new_tokens"],
                    "style": m2.get("style"),
                    "em_per_1k_gen_tokens": m2["efficiency"]["em_per_1k_gen_tokens"],
                    # Calibration summary
                    "ece": m2["calibration"]["ece"],
                    "mean_answer_conf": m2["answer_conf_stats"]["mean"],
                }
            )

        out_rows.append(result)

        # Free some memory between runs
        torch.cuda.empty_cache()

    # Write summary CSV
    fieldnames = sorted({k for row in out_rows for k in row.keys()})
    with open(args.results_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(f"[ok] wrote {args.results_csv}")


if __name__ == "__main__":
    main()
