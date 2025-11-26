# cotxp/eval/sweep.py
from __future__ import annotations
import os
import csv
import json
import argparse
import time
from typing import List, Dict, Any, Optional

import torch 

from cotxp.configs.config import load_config
from cotxp.evaluate.eval import load_model_and_tokenizer, evaluate_loss_only, evaluate_em

def _resolve_run_dir(run_root: str, experiment_id: str) -> str:
    # Prefer exact match; else pick the most recent dir that starts with experiment_id
    exact = os.path.join(run_root, experiment_id)
    if os.path.isdir(exact): 
        return exact
    cands = [os.path.join(run_root, d) for d in os.listdir(run_root) if d.startswith(experiment_id)]
    if not cands:
        raise FileNotFoundError(f"No run dir for {experiment_id} under {run_root}")
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="CSV with columns: experiment_id,config_path")
    ap.add_argument("--run-root", default="runs")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--results-csv", required=True)
    ap.add_argument("--loss-only", action="store_true")
    ap.add_argument("--em", action="store_true")
    ap.add_argument("--max-new", type=int, default=None)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest)))
    out_rows: List[Dict[str, Any]] = []

    for r in rows:
        exp = r["experiment_id"]
        cfg_path = r["config_path"]
        print(f"\n=========== {exp} ===========")
        run_dir = _resolve_run_dir(args.run_root, exp)

        cfg = load_config(cfg_path)
        model, tok = load_model_and_tokenizer(cfg, run_dir, device_map={"": 0})

        result = {"experiment_id": exp, "run_dir": run_dir, "config_path": cfg_path, "split": args.split}

        if args.loss_only:
            m = evaluate_loss_only(cfg, model, tok, args.split, limit=args.limit, batch_size=1)
            result.update({"eval_loss": m["eval_loss"], "ppl": m["eval_ppl"], "count": m["count"]})

        if args.em:
            m2 = evaluate_em(cfg, model, tok, args.split, limit=args.limit, max_new_tokens=args.max_new, save_dir=os.path.join(run_dir, "eval", f"{args.split}-sweep"))
            result.update({"em": m2["em"], "avg_tokens_out": m2["avg_tokens_out"], "avg_latency_ms": m2["avg_latency_ms"], "count": m2["count"]})

        out_rows.append(result)
        
        # Free some memory between runs
        del model
        torch.cuda.empty_cache()

    # Write summary
    fieldnames = sorted(set(k for row in out_rows for k in row.keys()))
    with open(args.results_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(out_rows)
    print(f"[ok] wrote {args.results_csv}")

if __name__ == "__main__":
    main()
