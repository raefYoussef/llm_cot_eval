#!/usr/bin/env python
"""
plot_eval.py

Collect eval metrics from multiple runs and generate comparison plots.

Intended to compare regimes (da/scot/scotw/hint/fewshots) and
eval styles (minimal/cot_hint/cot_fewshot) across models.
"""

import os
import json
import argparse
from typing import List, Dict, Any

import pandas as pd
import matplotlib.pyplot as plt


# ---------- helpers ----------

def _color_map_for_labels(labels):
    """
    Assign a distinct color to each label using a tab20 colormap.
    Returns dict: label -> rgba color.
    """
    labels = list(labels)
    n = max(1, len(labels))
    cmap = plt.get_cmap("tab20")
    return {lab: cmap(i / float(n)) for i, lab in enumerate(labels)}


def find_eval_dir(run_dir: str, split: str = "test", prefer_tag: str = "BASE") -> str:
    """
    Pick an eval subdir under run_dir/eval for the given split.

    - If an eval dir named f"{split}-{prefer_tag}" exists, return that.
    - Else, choose the lexicographically last f"{split}-*" subdir.
    """
    eval_root = os.path.join(run_dir, "eval")
    if not os.path.isdir(eval_root):
        raise FileNotFoundError(f"No eval/ directory in {run_dir}")

    # candidate subdirs for this split
    subdirs = [
        d
        for d in os.listdir(eval_root)
        if d.startswith(f"{split}-") and os.path.isdir(os.path.join(eval_root, d))
    ]
    if not subdirs:
        raise FileNotFoundError(f"No eval subdirs for split={split} in {eval_root}")

    preferred_name = f"{split}-{prefer_tag}"
    if preferred_name in subdirs:
        return os.path.join(eval_root, preferred_name)

    subdirs.sort()
    return os.path.join(eval_root, subdirs[-1])


def load_metrics_file(eval_dir: str) -> Dict[str, Any]:
    """
    Load metrics.json and return the em_eval block plus top-level run metadata.
    """
    mpath = os.path.join(eval_dir, "metrics.json")
    with open(mpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "em_eval" in data:
        row = data["em_eval"]
        row["run"] = data.get("run")
        row["config_hash"] = data.get("config_hash")
        row["experiment_id"] = data.get("experiment_id")
        return row
    return data


def parse_run_name(run_dir: str) -> Dict[str, Any]:
    """
    Parse run directory name of the form:
      A_da_tokens_qwen_seed_42
    into fields:
      tag=A, regime=da, flavor=tokens, model=qwen, seed=42
    """
    name = os.path.basename(os.path.normpath(run_dir))
    parts = name.split("_")
    tag = parts[0] if parts else ""
    regime = parts[1] if len(parts) > 1 else ""
    flavor = parts[2] if len(parts) > 2 else ""
    model = parts[3] if len(parts) > 3 else ""
    seed = parts[-1] if parts and len(parts) >= 2 and parts[-2] == "seed" else None
    return {
        "run_name": name,
        "tag": tag,
        "regime": regime,
        "flavor": flavor,
        "model": model,
        "seed": seed,
    }


def collect_runs(run_dirs: List[str], split: str = "test") -> pd.DataFrame:
    """
    Collect key metrics from a list of run directories into a DataFrame.
    Each row = one eval run (typically one seed x one regime).
    """
    rows = []
    for rd in run_dirs:
        try:
            meta = parse_run_name(rd)
            eval_dir = find_eval_dir(rd, split=split, prefer_tag="BASE")
            m = load_metrics_file(eval_dir)
        except FileNotFoundError as e:
            # Skip dirs that don't look like real runs (e.g., the top-level 'runs/' itself)
            print(f"[warn] skipping {rd}: {e}")
            continue

        calib = m.get("calibration", {}) or {}
        ans_conf = m.get("answer_conf_stats", {}) or {}
        eff = m.get("efficiency", {}) or {}

        row = {
            **meta,
            "split": m.get("split", split),
            "style": m.get("style"),
            "eval_tag": m.get("eval_tag"),
            "em": m.get("em"),
            "truncation_rate": m.get("truncation_rate"),
            "avg_latency_ms": m.get("avg_latency_ms"),
            "avg_tokens_in": m.get("avg_tokens_in"),
            "avg_tokens_out": m.get("avg_tokens_out"),
            "decode_max_new_tokens": m.get("decode_max_new_tokens"),
            "em_per_1k_gen_tokens": eff.get("em_per_1k_gen_tokens"),
            "ece": calib.get("ece"),
            "mean_answer_conf": ans_conf.get("mean"),
            "count": m.get("count"),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def _ensure_out_dir(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)


# ---------- plotting ----------

def plot_em_by_model_tag(df: pd.DataFrame, out_dir: str) -> None:
    """
    Bar chart: EM by model and regime (averaged over seeds).
    """
    if df.empty:
        return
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
    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_by_model_regime.png"))
    plt.close()


def plot_em_by_regime_style(df: pd.DataFrame, out_dir: str) -> None:
    """
    Bar chart: EM by regime and eval style (minimal / cot_hint / cot_fewshot).
    Averages over seeds and models.
    """
    if df.empty:
        return
    sub = df.dropna(subset=["style"]).copy()
    if sub.empty:
        return
    pivot = sub.pivot_table(
        index="regime",
        columns="style",
        values="em",
        aggfunc="mean",
    )
    ax = pivot.plot(kind="bar")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM by Regime and Eval Style")
    ax.set_ylim(0.0, 1.0)
    ax.legend(title="Style", fontsize="small")
    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_by_regime_style.png"))
    plt.close()


def plot_ece_by_regime_style(df: pd.DataFrame, out_dir: str) -> None:
    """
    Bar chart: ECE by regime and eval style.
    """
    if df.empty:
        return
    sub = df.dropna(subset=["style", "ece"]).copy()
    if sub.empty:
        return
    pivot = sub.pivot_table(
        index="regime",
        columns="style",
        values="ece",
        aggfunc="mean",
    )
    ax = pivot.plot(kind="bar")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title("ECE by Regime and Eval Style")
    ax.legend(title="Style", fontsize="small")
    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "ece_by_regime_style.png"))
    plt.close()


def plot_efficiency_by_regime_style(df: pd.DataFrame, out_dir: str) -> None:
    """
    Bar chart: EM per 1k generated tokens by regime and style.
    """
    if df.empty:
        return
    sub = df.dropna(subset=["style", "em_per_1k_gen_tokens"]).copy()
    if sub.empty:
        return
    pivot = sub.pivot_table(
        index="regime",
        columns="style",
        values="em_per_1k_gen_tokens",
        aggfunc="mean",
    )
    ax = pivot.plot(kind="bar")
    ax.set_ylabel("EM per 1k generated tokens")
    ax.set_title("Efficiency by Regime and Eval Style")
    ax.legend(title="Style", fontsize="small")
    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "efficiency_by_regime_style.png"))
    plt.close()


def plot_em_vs_tokens(df: pd.DataFrame, out_dir: str) -> None:
    """
    Scatter: EM vs avg_tokens_out.
    Each (model, mode) pair gets its own color.
    """
    if df.empty:
        return
    sub = df.dropna(subset=["avg_tokens_out", "em"]).copy()
    if sub.empty:
        return

    sub["mode"] = sub.apply(
        lambda r: f"{r['regime']}/{r['style']}" if pd.notnull(r["style"]) else r["regime"],
        axis=1,
    )
    sub["series"] = sub.apply(
        lambda r: f"{r['model']}-{r['mode']}",
        axis=1,
    )

    series_labels = sorted(sub["series"].unique())
    colors = _color_map_for_labels(series_labels)

    fig, ax = plt.subplots()

    for (model, mode), grp in sub.groupby(["model", "mode"]):
        label = f"{model}-{mode}"
        ax.scatter(
            grp["avg_tokens_out"],
            grp["em"],
            label=label,
            color=colors[label],
        )

    ax.set_xlabel("Avg generated tokens (out)")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs output length")

    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize="x-small")

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_tokens.png"))
    plt.close()


def plot_em_vs_latency(df: pd.DataFrame, out_dir: str) -> None:
    """
    Scatter: EM vs avg latency.
    Each (model, mode) pair gets its own color.
    """
    if df.empty:
        return
    sub = df.dropna(subset=["avg_latency_ms", "em"]).copy()
    if sub.empty:
        return

    sub["mode"] = sub.apply(
        lambda r: f"{r['regime']}/{r['style']}" if pd.notnull(r["style"]) else r["regime"],
        axis=1,
    )
    sub["series"] = sub.apply(
        lambda r: f"{r['model']}-{r['mode']}",
        axis=1,
    )

    series_labels = sorted(sub["series"].unique())
    colors = _color_map_for_labels(series_labels)

    fig, ax = plt.subplots()

    for (model, mode), grp in sub.groupby(["model", "mode"]):
        label = f"{model}-{mode}"
        ax.scatter(
            grp["avg_latency_ms"],
            grp["em"],
            label=label,
            color=colors[label],
        )

    ax.set_xlabel("Avg latency (ms)")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs latency")

    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize="x-small")

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_latency.png"))
    plt.close()


def plot_em_vs_ece(df: pd.DataFrame, out_dir: str) -> None:
    """
    Scatter: EM vs ECE, to see accuracy vs calibration tradeoff.
    Each (model, mode) pair gets its own color.
    """
    if df.empty:
        return
    sub = df.dropna(subset=["em", "ece"]).copy()
    if sub.empty:
        return

    sub["mode"] = sub.apply(
        lambda r: f"{r['regime']}/{r['style']}" if pd.notnull(r["style"]) else r["regime"],
        axis=1,
    )
    sub["series"] = sub.apply(
        lambda r: f"{r['model']}-{r['mode']}",
        axis=1,
    )

    series_labels = sorted(sub["series"].unique())
    colors = _color_map_for_labels(series_labels)

    fig, ax = plt.subplots()

    for (model, mode), grp in sub.groupby(["model", "mode"]):
        label = f"{model}-{mode}"
        ax.scatter(
            grp["ece"],
            grp["em"],
            label=label,
            color=colors[label],
        )

    ax.set_xlabel("ECE (lower is better)")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs ECE by Model / Mode")

    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize="x-small")

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_ece.png"))
    plt.close()


def plot_em_vs_confidence(df: pd.DataFrame, out_dir: str) -> None:
    """
    Scatter: EM vs mean answer confidence.
    Each (model, mode) pair gets its own color.
    """
    if df.empty:
        return
    sub = df.dropna(subset=["em", "mean_answer_conf"]).copy()
    if sub.empty:
        return

    sub["mode"] = sub.apply(
        lambda r: f"{r['regime']}/{r['style']}" if pd.notnull(r["style"]) else r["regime"],
        axis=1,
    )
    sub["series"] = sub.apply(
        lambda r: f"{r['model']}-{r['mode']}",
        axis=1,
    )

    series_labels = sorted(sub["series"].unique())
    colors = _color_map_for_labels(series_labels)

    fig, ax = plt.subplots()

    for (model, mode), grp in sub.groupby(["model", "mode"]):
        label = f"{model}-{mode}"
        ax.scatter(
            grp["mean_answer_conf"],
            grp["em"],
            label=label,
            color=colors[label],
        )

    ax.set_xlabel("Mean answer confidence")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs mean answer confidence")

    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize="x-small")

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_mean_conf.png"))
    plt.close()


def plot_em_vs_tokens_by_regime(df: pd.DataFrame, out_dir: str) -> None:
    """
    Line plot: EM vs avg_tokens_out, one line per regime.
    Useful when you sweep decoding caps and want the tradeoff directly.
    """
    if df.empty:
        return

    sub = df.dropna(subset=["avg_tokens_out", "em", "regime"]).copy()
    if sub.empty:
        return

    regimes = sorted(sub["regime"].unique())
    colors = _color_map_for_labels(regimes)

    fig, ax = plt.subplots()

    for regime, grp in sub.groupby("regime"):
        grp = grp.sort_values("avg_tokens_out")
        ax.plot(
            grp["avg_tokens_out"],
            grp["em"],
            marker="o",
            linestyle="-",
            label=regime,
            color=colors[regime],
        )

    ax.set_xlabel("Avg generated tokens (out)")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs output length by regime")
    ax.set_ylim(0.0, 1.0)
    ax.legend(title="Regime", fontsize="small")

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_tokens_by_regime.png"))
    plt.close()


def plot_em_vs_tokens_by_style(df: pd.DataFrame, out_dir: str) -> None:
    """
    Line plot: EM vs avg_tokens_out, one line per eval style
    (minimal / cot_hint / cot_fewshot).
    """
    if df.empty:
        return

    sub = df.dropna(subset=["avg_tokens_out", "em", "style"]).copy()
    if sub.empty:
        return

    styles = sorted(sub["style"].unique())
    colors = _color_map_for_labels(styles)

    fig, ax = plt.subplots()

    for style, grp in sub.groupby("style"):
        grp = grp.sort_values("avg_tokens_out")
        ax.plot(
            grp["avg_tokens_out"],
            grp["em"],
            marker="o",
            linestyle="-",
            label=style,
            color=colors[style],
        )

    ax.set_xlabel("Avg generated tokens (out)")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs output length by eval style")
    ax.set_ylim(0.0, 1.0)
    ax.legend(title="Style", fontsize="small")

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_tokens_by_style.png"))
    plt.close()


# ---------- CLI ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        help="List of run directories (e.g. runs/A_da_tokens_qwen_seed_42 ...)",
    )
    ap.add_argument(
        "--runs-dir",
        default=None,
        help="Directory whose immediate subdirectories are treated as runs (e.g. 'runs')",
    )
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default="plots")
    args = ap.parse_args()

    run_dirs: List[str] = []

    if args.runs:
        run_dirs.extend(args.runs)

    if args.runs_dir:
        if not os.path.isdir(args.runs_dir):
            raise FileNotFoundError(f"--runs-dir {args.runs_dir} is not a directory")
        for d in sorted(os.listdir(args.runs_dir)):
            full = os.path.join(args.runs_dir, d)
            if os.path.isdir(full):
                run_dirs.append(full)

    # Deduplicate while preserving order
    seen = set()
    deduped: List[str] = []
    for rd in run_dirs:
        if rd not in seen:
            seen.add(rd)
            deduped.append(rd)
    run_dirs = deduped

    if not run_dirs:
        raise ValueError("No runs provided. Use --runs and/or --runs-dir.")

    df = collect_runs(run_dirs, split=args.split)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, "eval_summary.csv"), index=False)

    # Core plots
    plot_em_by_model_tag(df, args.out_dir)
    plot_em_by_regime_style(df, args.out_dir)
    plot_ece_by_regime_style(df, args.out_dir)
    plot_efficiency_by_regime_style(df, args.out_dir)
    plot_em_vs_tokens(df, args.out_dir)
    plot_em_vs_latency(df, args.out_dir)
    plot_em_vs_ece(df, args.out_dir)
    plot_em_vs_confidence(df, args.out_dir)
    plot_em_vs_tokens_by_regime(df, args.out_dir)
    plot_em_vs_tokens_by_style(df, args.out_dir)


if __name__ == "__main__":
    main()
