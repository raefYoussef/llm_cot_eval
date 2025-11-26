#!/usr/bin/env python3
# scripts/run_sweep.py
from __future__ import annotations
import os, sys, csv, time, glob, json, argparse, subprocess
from pathlib import Path
import yaml

# ---------- helpers ----------

def read_rows(csv_path: str):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if not row.get("experiment_id") or not row.get("config_path"):
                continue
            rows.append((row["experiment_id"], row["config_path"]))
    return rows

def load_run_root_from_yaml(cfg_path: str) -> str:
    with open(cfg_path, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    run_root = (y.get("paths", {}) or {}).get("run_root") or "runs"
    return os.path.abspath(os.path.expanduser(run_root))

def list_runs_for_experiment(run_root: str, exp_id: str):
    pat = os.path.join(run_root, f"{exp_id}*")
    dirs = [d for d in glob.glob(pat) if os.path.isdir(d)]
    dirs.sort(key=lambda p: os.path.getmtime(p))
    return dirs

def newest_eval_metrics(run_dir: str, split: str) -> dict | None:
    pat = os.path.join(run_dir, "eval", f"{split}-*", "metrics.json")
    cands = [p for p in glob.glob(pat) if os.path.isfile(p)]
    if not cands:
        return None
    cands.sort(key=lambda p: os.path.getmtime(p))
    try:
        return json.load(open(cands[-1], "r"))
    except Exception:
        return None

def run_cmd(cmd: list[str], env: dict | None = None) -> int:
    print(">>", " ".join(cmd))
    return subprocess.call(cmd, env=env)

def find_new_run_dir(run_root: str, exp_id: str, before: list[str]) -> str | None:
    after = list_runs_for_experiment(run_root, exp_id)
    new_dirs = [d for d in after if d not in set(before)]
    if new_dirs:
        new_dirs.sort(key=lambda p: os.path.getmtime(p))
        return new_dirs[-1]
    # fallback: just take the newest for that experiment
    return after[-1] if after else None

# ---------- main sweep ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV with experiment_id,config_path")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value (e.g., 0). If omitted, keep current env.")
    ap.add_argument("--eval", action="store_true", help="Run eval after training")
    ap.add_argument("--split", default="test", choices=["train","dev","test"])
    ap.add_argument("--max-new", type=int, default=None, help="Override max_new_tokens for eval")
    ap.add_argument("--limit", type=int, default=None, help="Eval limit (for quick runs)")
    ap.add_argument("--hf-offline", action="store_true", help="Set HF offline env vars")
    ap.add_argument("--summary-out", default="sweep_summary.csv", help="Where to write the summary CSV")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_rows(args.csv)
    if not rows:
        print("No rows found in CSV.", file=sys.stderr); sys.exit(2)

    # base env
    env = os.environ.copy()
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        
    # recommended stability defaults
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("WANDB_MODE", "offline")
    if args.hf_offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    else:
        del os.environ['HF_HUB_OFFLINE']
        del os.environ['TRANSFORMERS_OFFLINE']

    results = []

    for exp_id, cfg_path in rows:
        cfg_path = os.path.abspath(cfg_path)
        if not os.path.isfile(cfg_path):
            print(f"[{exp_id}] MISSING config: {cfg_path}", file=sys.stderr)
            results.append({"experiment_id": exp_id, "config_path": cfg_path, "status": "cfg_missing"})
            continue

        run_root = load_run_root_from_yaml(cfg_path)
        before = list_runs_for_experiment(run_root, exp_id)

        print(f"\n=== {exp_id} ===")
        print(f"config: {cfg_path}")
        print(f"run_root: {run_root}")

        if args.dry_run:
            print("[dry-run] skipping training")
            train_rc = 0
        else:
            train_rc = run_cmd([sys.executable, "-m", "cotxp.train.train", "--config", cfg_path], env=env)

        if train_rc != 0:
            print(f"[{exp_id}] TRAIN FAILED rc={train_rc}", file=sys.stderr)
            results.append({"experiment_id": exp_id, "config_path": cfg_path, "status": "train_failed"})
            continue

        # detect the newly created run dir
        run_dir = find_new_run_dir(run_root, exp_id, before)
        if not run_dir:
            print(f"[{exp_id}] Could not locate run dir under {run_root}", file=sys.stderr)
            results.append({"experiment_id": exp_id, "config_path": cfg_path, "status": "no_run_dir"})
            continue

        row_out = {
            "experiment_id": exp_id,
            "config_path": cfg_path,
            "run_dir": run_dir,
            "status": "trained",
        }

        if args.eval and not args.dry_run:
            # run EM eval (loss-only optional if you want)
            eval_cmd = [
                sys.executable, "-m", "cotxp.evaluate.eval",
                "--config", cfg_path,
                "--run", run_dir,
                "--em",
                "--split", args.split,
            ]
            if args.max_new is not None:
                eval_cmd += ["--max-new", str(args.max_new)]
            if args.limit is not None:
                eval_cmd += ["--limit", str(args.limit)]

            rc = run_cmd(eval_cmd, env=env)
            if rc != 0:
                print(f"[{exp_id}] EVAL FAILED rc={rc}", file=sys.stderr)
                row_out.update({"eval_status": "failed"})
            else:
                # find the newest metrics.json under run_dir/eval/{split}-*
                summ = newest_eval_metrics(run_dir, args.split)
                row_out.update({"eval_status": "ok"})
                if summ and "em_eval" in summ:
                    m = summ["em_eval"]
                    row_out.update({
                        "em": m.get("em"),
                        "truncation_rate": m.get("truncation_rate"),
                        "avg_latency_ms": m.get("avg_latency_ms"),
                        "avg_tokens_out": m.get("avg_tokens_out"),
                        "decode_max_new_tokens": m.get("decode_max_new_tokens"),
                        "eval_dir": os.path.dirname(os.path.join(run_dir, "eval")),
                    })
        results.append(row_out)
        # brief pause to ensure distinct mtimes
        time.sleep(0.5)

    # write summary CSV
    out_path = Path(args.summary_out).absolute()
    keys = sorted({k for r in results for k in r.keys()})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(results)

    print(f"\n[done] wrote summary: {out_path}")
    # pretty print a quick table to stdout
    for r in results:
        print(f"- {r.get('experiment_id')}: {r.get('status')} "
              f"{'(EM=' + str(round(r.get('em', 0.0),4)) + ')' if 'em' in r else ''} "
              f"run={r.get('run_dir')}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
