#!/usr/bin/env python
"""
plot_eval.py

Collect eval metrics from multiple runs and generate comparison plots.

Regime-centric:
  - Bars: metric vs regime, with bars for each model + overall avg.
  - Scatter: EM vs tokens/latency/ECE/confidence, color by Regime, marker by model.
"""

import os
import json
import argparse
from typing import List, Dict, Any

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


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
            print(f"[warn] skipping {rd}: {e}")
            continue

        calib = m.get("calibration", {}) or {}
        ans_conf = m.get("answer_conf_stats", {}) or {}
        eff = m.get("efficiency", {}) or {}

        row = {
            **meta,
            "split": m.get("split", split),
            "style": m.get("style"),  # kept for completeness, but not central now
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


# ---------- regime-centric bar plots (model + avg) ----------

def plot_metric_by_regime_model_avg(
    df: pd.DataFrame,
    metric: str,
    y_label: str,
    title: str,
    filename: str,
    out_dir: str,
    ylim: tuple | None = None,
) -> None:
    """
    Bar chart: metric vs regime, with bars for each model + overall avg.
    """
    if df.empty:
        return

    sub = df.dropna(subset=["regime", "model", metric]).copy()
    if sub.empty:
        return

    # Mean per (regime, model)
    grouped = (
        sub.groupby(["regime", "model"])[metric]
        .mean()
        .reset_index()
    )

    # Overall mean per regime (across models) as "avg"
    avg = (
        grouped.groupby("regime")[metric]
        .mean()
        .reset_index()
    )
    avg["model"] = "avg"

    combined = pd.concat([grouped, avg], ignore_index=True)

    # Order models with "avg" last
    models = sorted([m for m in combined["model"].unique() if m != "avg"]) + ["avg"]
    regimes = sorted(combined["regime"].unique())

    pivot = combined.pivot(index="regime", columns="model", values=metric)
    pivot = pivot.reindex(index=regimes, columns=models)

    ax = pivot.plot(kind="bar")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(title="Model", fontsize="small")

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename))
    plt.close()


# ---------- scatter plots with color=regime, marker=model ----------

def _scatter_with_regime_model_legend(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    filename: str,
    out_dir: str,
) -> None:
    """
    Generic scatter: x_col vs y_col, color-coded by Regime and marker-coded by model.
    """
    if df.empty:
        return

    sub = df.dropna(subset=[x_col, y_col, "regime", "model"]).copy()
    if sub.empty:
        return

    regimes = sorted(sub["regime"].unique())
    models = sorted(sub["model"].unique())

    regime_colors = _color_map_for_labels(regimes)
    marker_list = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
    model_markers = {
        m: marker_list[i % len(marker_list)]
        for i, m in enumerate(models)
    }

    fig, ax = plt.subplots()

    # Plot points
    for _, row in sub.iterrows():
        ax.scatter(
            row[x_col],
            row[y_col],
            color=regime_colors[row["regime"]],
            marker=model_markers[row["model"]],
            alpha=0.8,
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)

    # Build two separate legends: one for regimes (colors), one for models (markers)
    regime_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=regime_colors[r],
            label=r,
        )
        for r in regimes
    ]
    model_handles = [
        Line2D(
            [0],
            [0],
            marker=model_markers[m],
            linestyle="",
            color="black",
            markerfacecolor="none",
            label=m,
        )
        for m in models
    ]

    first_legend = ax.legend(
        handles=regime_handles,
        title="Regime",
        loc="best",
        fontsize="x-small",
    )
    ax.add_artist(first_legend)
    ax.legend(
        handles=model_handles,
        title="Model",
        loc="lower left",
        fontsize="x-small",
    )

    _ensure_out_dir(out_dir)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename))
    plt.close()


def plot_em_vs_tokens(df: pd.DataFrame, out_dir: str) -> None:
    _scatter_with_regime_model_legend(
        df,
        x_col="avg_tokens_out",
        y_col="em",
        x_label="Avg generated tokens (out)",
        y_label="Exact Match (EM)",
        title="EM vs output length (run-level)",
        filename="em_vs_tokens.png",
        out_dir=out_dir,
    )


def plot_em_vs_latency(df: pd.DataFrame, out_dir: str) -> None:
    _scatter_with_regime_model_legend(
        df,
        x_col="avg_latency_ms",
        y_col="em",
        x_label="Avg latency (ms)",
        y_label="Exact Match (EM)",
        title="EM vs latency (run-level)",
        filename="em_vs_latency.png",
        out_dir=out_dir,
    )


def plot_em_vs_ece(df: pd.DataFrame, out_dir: str) -> None:
    _scatter_with_regime_model_legend(
        df,
        x_col="ece",
        y_col="em",
        x_label="ECE (lower is better)",
        y_label="Exact Match (EM)",
        title="EM vs ECE by Regime/model",
        filename="em_vs_ece.png",
        out_dir=out_dir,
    )


def plot_em_vs_confidence(df: pd.DataFrame, out_dir: str) -> None:
    _scatter_with_regime_model_legend(
        df,
        x_col="mean_answer_conf",
        y_col="em",
        x_label="Mean answer confidence",
        y_label="Exact Match (EM)",
        title="EM vs mean answer confidence",
        filename="em_vs_mean_conf.png",
        out_dir=out_dir,
    )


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

    # Regime-centric bars: model + avg
    plot_metric_by_regime_model_avg(
        df,
        metric="em",
        y_label="Exact Match (EM)",
        title="EM by Regime",
        filename="em_by_regime_model_avg.png",
        out_dir=args.out_dir,
        ylim=(0.0, 1.0),
    )
    plot_metric_by_regime_model_avg(
        df,
        metric="ece",
        y_label="ECE (lower is better)",
        title="ECE by Regime",
        filename="ece_by_regime_model_avg.png",
        out_dir=args.out_dir,
        ylim=None,
    )
    plot_metric_by_regime_model_avg(
        df,
        metric="em_per_1k_gen_tokens",
        y_label="EM per 1k generated tokens",
        title="Efficiency by Regime",
        filename="efficiency_by_regime_model_avg.png",
        out_dir=args.out_dir,
        ylim=None,
    )
    plot_metric_by_regime_model_avg(
        df,
        metric="truncation_rate",
        y_label="Truncation rate",
        title="Truncation rate by Regime",
        filename="truncation_by_regime_model_avg.png",
        out_dir=args.out_dir,
        ylim=(0.0, 1.0),
    )
    plot_metric_by_regime_model_avg(
        df,
        metric="avg_tokens_out",
        y_label="Avg generated tokens (out)",
        title="Avg output length by Regime",
        filename="tokens_out_by_regime_model_avg.png",
        out_dir=args.out_dir,
        ylim=None,
    )
    plot_metric_by_regime_model_avg(
        df,
        metric="avg_latency_ms",
        y_label="Avg latency (ms)",
        title="Avg latency by Regime",
        filename="latency_by_regime_model_avg.png",
        out_dir=args.out_dir,
        ylim=None,
    )

    # Run-level scatter plots
    plot_em_vs_tokens(df, args.out_dir)
    plot_em_vs_latency(df, args.out_dir)
    plot_em_vs_ece(df, args.out_dir)
    plot_em_vs_confidence(df, args.out_dir)


if __name__ == "__main__":
    main()
