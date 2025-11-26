#!/usr/bin/env python
"""
# analyze_eval_runs.py

Collect eval metrics from multiple runs and generate comparison plots.
"""

import os
import json
import argparse
from typing import List, Dict, Any

import pandas as pd
import matplotlib.pyplot as plt


# ---------- helpers ----------

def find_latest_eval_dir(run_dir: str, split: str = "test") -> str:
    eval_root = os.path.join(run_dir, "eval")
    if not os.path.isdir(eval_root):
        raise FileNotFoundError(f"No eval/ directory in {run_dir}")
    subdirs = [
        d for d in os.listdir(eval_root)
        if d.startswith(f"{split}-") and os.path.isdir(os.path.join(eval_root, d))
    ]
    if not subdirs:
        raise FileNotFoundError(f"No eval subdirs for split={split} in {eval_root}")
    subdirs.sort()
    return os.path.join(eval_root, subdirs[-1])


def load_metrics_file(eval_dir: str) -> Dict[str, Any]:
    mpath = os.path.join(eval_dir, "metrics.json")
    with open(mpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "em_eval" in data:
        row = data["em_eval"]
        row["run"] = data.get("run")
        row["config_hash"] = data.get("config_hash")
        return row
    return data


def parse_run_name(run_dir: str) -> Dict[str, Any]:
    name = os.path.basename(os.path.normpath(run_dir))
    parts = name.split("_")
    # E.g. A_da_tokens_llama_seed_42
    tag = parts[0] if parts else ""
    regime = parts[1] if len(parts) > 1 else ""
    flavor = parts[2] if len(parts) > 2 else ""
    model = parts[3] if len(parts) > 3 else ""
    seed = parts[-1] if parts and parts[-2] == "seed" else None
    return {
        "run_name": name,
        "tag": tag,
        "regime": regime,
        "flavor": flavor,
        "model": model,
        "seed": seed,
    }


def collect_runs(run_dirs: List[str], split: str = "test") -> pd.DataFrame:
    rows = []
    for rd in run_dirs:
        meta = parse_run_name(rd)
        eval_dir = find_latest_eval_dir(rd, split=split)
        m = load_metrics_file(eval_dir)
        row = {
            **meta,
            "split": m.get("split", split),
            "em": m.get("em"),
            "truncation_rate": m.get("truncation_rate"),
            "avg_latency_ms": m.get("avg_latency_ms"),
            "avg_tokens_in": m.get("avg_tokens_in"),
            "avg_tokens_out": m.get("avg_tokens_out"),
            "decode_max_new_tokens": m.get("decode_max_new_tokens"),
            "style": m.get("style"),
            "em_per_1k_gen_tokens": m.get("efficiency", {}).get("em_per_1k_gen_tokens"),
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


# ---------- plotting ----------

def plot_em_by_model_tag(df: pd.DataFrame, out_dir: str) -> None:
    # group by model and regime
    pivot = df.pivot_table(
        index="model",
        columns="regime",
        values="em",
        aggfunc="mean",
    )
    ax = pivot.plot(kind="bar")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM by Model and Regime")
    ax.set_ylim(0.0, 1.0)
    ax.legend(title="Regime")
    os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_by_model_tag.png"))
    plt.close()


def plot_em_vs_tokens(df: pd.DataFrame, out_dir: str) -> None:
    fig, ax = plt.subplots()
    for (model, regime), sub in df.groupby(["model", "regime"]):
        ax.scatter(sub["avg_tokens_out"], sub["em"], label=f"{regime}-{model}")
    ax.set_xlabel("Avg generated tokens (out)")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs output length")
    handles, labels = ax.get_legend_handles_labels()
    # dedupe legend labels
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize="small")
    os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_tokens.png"))
    plt.close()


def plot_em_vs_latency(df: pd.DataFrame, out_dir: str) -> None:
    fig, ax = plt.subplots()
    for (model, regime), sub in df.groupby(["model", "regime"]):
        ax.scatter(sub["avg_latency_ms"], sub["em"], label=f"{regime}-{model}")
    ax.set_xlabel("Avg latency (ms)")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs latency")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize="small")
    os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_latency.png"))
    plt.close()


# ---------- CLI ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="List of run directories (e.g. runs/A_da_tokens_qwen_seed_42 ...)",
    )
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default="plots")
    args = ap.parse_args()

    df = collect_runs(args.runs, split=args.split)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, "eval_summary.csv"), index=False)

    plot_em_by_model_tag(df, args.out_dir)
    plot_em_vs_tokens(df, args.out_dir)
    plot_em_vs_latency(df, args.out_dir)


if __name__ == "__main__":
    main()
