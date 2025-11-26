# cotxp/eval/sweep.py
from __future__ import annotations
import os
import csv
import json
import argparse
from typing import List, Dict, Any, Optional

import torch

from cotxp.configs.config import load_config
from cotxp.evaluate.eval import load_model_and_tokenizer, evaluate_loss_only, evaluate_em


def _resolve_run_dir(run_root: str, experiment_id: str) -> str:
    """
    Prefer exact match; else pick the most recent dir that starts with experiment_id.
    """
    exact = os.path.join(run_root, experiment_id)
    if os.path.isdir(exact):
        return exact
    cands = [
        os.path.join(run_root, d)
        for d in os.listdir(run_root)
        if d.startswith(experiment_id)
    ]
    if not cands:
        raise FileNotFoundError(f"No run dir for {experiment_id} under {run_root}")
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        required=True,
        help="CSV with columns: experiment_id,config_path[,eval_tag,style,fewshot_file,split,max_new]",
    )
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("--default-split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--results-csv", required=True)
    ap.add_argument("--loss-only", action="store_true")
    ap.add_argument("--em", action="store_true")
    ap.add_argument("--default-max-new", type=int, default=None)
    # ap.add_argument("--hf-offline", action="store_true", help="Set HF offline env vars")
    # ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value (e.g., 0). If omitted, keep current env.")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest)))
    out_rows: List[Dict[str, Any]] = []

    for r in rows:
        exp = r["experiment_id"]
        cfg_path = r["config_path"]
        eval_tag = (r.get("eval_tag") or "").strip() or None
        style_override = (r.get("style") or "").strip() or None
        fewshot_file = (r.get("fewshot_file") or "").strip() or None
        split = (r.get("split") or "").strip() or args.default_split
        max_new = r.get("max_new")
        max_new_tokens = int(max_new) if max_new not in (None, "") else args.default_max_new

        print(f"\n=========== {exp} [{eval_tag or 'sweep'}] ===========")
        run_dir = _resolve_run_dir(args.run_root, exp)

        cfg = load_config(cfg_path)
        model, tok = load_model_and_tokenizer(cfg, run_dir, device_map={"": 0})

        result: Dict[str, Any] = {
            "experiment_id": exp,
            "eval_tag": eval_tag,
            "run_dir": run_dir,
            "config_path": cfg_path,
            "split": split,
            "style_override": style_override,
            "fewshot_file": fewshot_file,
            "max_new_tokens": max_new_tokens,
        }

        if args.loss_only:
            m = evaluate_loss_only(
                cfg, model, tok, split, limit=args.limit, batch_size=1
            )
            result.update(
                {
                    "eval_loss": m["eval_loss"],
                    "ppl": m["eval_ppl"],
                    "count_loss": m["count"],
                    "runtime_sec_loss": m["runtime_sec"],
                }
            )

        if args.em:
            # choose an eval subdir name that encodes split + eval_tag
            tag = eval_tag or "sweep"
            save_dir = os.path.join(run_dir, "eval", f"{split}-{tag}")
            m2 = evaluate_em(
                cfg,
                model,
                tok,
                split,
                limit=args.limit,
                max_new_tokens=max_new_tokens,
                style_override=style_override,
                fewshot_file_override=fewshot_file,
                save_dir=save_dir,
            )

            # write per-run metrics.json too
            per_run_summary = {
                "experiment_id": exp,
                "run": run_dir,
                "split": split,
                "eval_tag": eval_tag,
                "em_eval": m2,
            }
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, "metrics.json"), "w") as f_json:
                json.dump(per_run_summary, f_json, indent=2)
        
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
                }
            )

        out_rows.append(result)

        # Free some memory between runs
        del model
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
