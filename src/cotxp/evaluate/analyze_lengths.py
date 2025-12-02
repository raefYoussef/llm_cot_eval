#!/usr/bin/env python
"""
analyze_lengths.py

Use predictions.jsonl to analyze token-length vs EM:
  - EM vs length bucket (per regime, averaged over models).
  - Length distributions for correct vs incorrect (per regime).
"""

import os
import json
import argparse
from typing import List, Dict, Any

import pandas as pd
import matplotlib.pyplot as plt


# ---------- shared helpers (same conventions as plot_eval.py) ----------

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


def _ensure_out_dir(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)


# ---------- loading predictions ----------

def collect_predictions(run_dirs: List[str], split: str = "test") -> pd.DataFrame:
    """
    Load per-example predictions from predictions.jsonl across runs.

    Returns DataFrame with columns at least:
      run_name, regime, model, tokens_out, correct
    """
    rows = []
    for rd in run_dirs:
        meta = parse_run_name(rd)
        regime = meta["regime"]
        model = meta["model"]

        try:
            eval_dir = find_eval_dir(rd, split=split, prefer_tag="BASE")
        except FileNotFoundError as e:
            print(f"[warn] skipping {rd}: {e}")
            continue

        preds_path = os.path.join(eval_dir, "predictions.jsonl")
        if not os.path.isfile(preds_path):
            print(f"[warn] no predictions.jsonl in {eval_dir}, skipping")
            continue

        with open(preds_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    j = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tokens_out = j.get("tokens_out")
                correct = bool(j.get("correct", False))
                rows.append(
                    {
                        "run_name": meta["run_name"],
                        "regime": regime,
                        "model": model,
                        "tokens_out": tokens_out,
                        "correct": correct,
                    }
                )

    df = pd.DataFrame(rows)
    return df


# ---------- length-bin EM analysis ----------

def plot_em_vs_length_bins(
    df_pred: pd.DataFrame,
    bin_edges: List[int],
    out_dir: str,
) -> None:
    """
    EM vs length-bin, per regime (averaged over models).

    bin_edges: list of bin boundaries, e.g. [0, 8, 16, 32, 64, 128, 256]
    """
    if df_pred.empty:
        return

    sub = df_pred.dropna(subset=["tokens_out", "regime"]).copy()
    if sub.empty:
        return

    # Ensure sorted edges, and optionally extend max if needed
    edges = sorted(bin_edges)
    max_len = sub["tokens_out"].max()
    if max_len is not None and max_len > edges[-1]:
        edges = edges + [int(max_len)]

    sub["length_bin"] = pd.cut(
        sub["tokens_out"],
        bins=edges,
        right=True,
        include_lowest=True,
    )

    # Compute EM per (regime, length_bin)
    grouped = (
        sub.groupby(["regime", "length_bin"])["correct"]
        .mean()
        .reset_index()
        .rename(columns={"correct": "em"})
    )

    if grouped.empty:
        return

    # Save EM per bin to CSV
    _ensure_out_dir(out_dir)
    grouped.to_csv(os.path.join(out_dir, "length_bins_em.csv"), index=False)

    # Compute bin midpoints and labels
    grouped["bin_mid"] = grouped["length_bin"].apply(
        lambda iv: 0.5 * (iv.left + iv.right) if iv is not None else None
    )
    grouped["bin_label"] = grouped["length_bin"].astype(str)

    regimes = sorted(grouped["regime"].unique())

    fig, ax = plt.subplots()

    for regime in regimes:
        g = grouped[grouped["regime"] == regime].sort_values("bin_mid")
        ax.plot(
            g["bin_mid"],
            g["em"],
            marker="o",
            linestyle="-",
            label=regime,
        )

    ax.set_xlabel("Output length (tokens_out) bin midpoint")
    ax.set_ylabel("Exact Match (EM)")
    ax.set_title("EM vs output length bin (averaged over models)")
    ax.set_ylim(0.0, 1.0)
    ax.legend(title="Regime", fontsize="small")

    # Use bin labels as x-ticks if not too many
    if len(grouped["length_bin"].unique()) <= 12:
        bins_sorted = (
            grouped[["length_bin", "bin_mid"]]
            .drop_duplicates()
            .sort_values("bin_mid")
        )
        ax.set_xticks(bins_sorted["bin_mid"].tolist())
        ax.set_xticklabels(
            [str(iv) for iv in bins_sorted["length_bin"].tolist()],
            rotation=45,
            ha="right",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "em_vs_length_bins.png"))
    plt.close()


# ---------- length distributions for correct vs incorrect ----------

def plot_length_distributions_correct_incorrect(
    df_pred: pd.DataFrame,
    bin_edges: List[int] | None,
    out_dir: str,
) -> None:
    """
    For each regime, plot histograms of tokens_out for correct vs incorrect answers.
    """
    if df_pred.empty:
        return

    sub_all = df_pred.dropna(subset=["tokens_out", "regime"]).copy()
    if sub_all.empty:
        return

    regimes = sorted(sub_all["regime"].unique())

    for regime in regimes:
        sub = sub_all[sub_all["regime"] == regime]
        correct = sub[sub["correct"]]["tokens_out"].tolist()
        incorrect = sub[~sub["correct"]]["tokens_out"].tolist()

        if not correct and not incorrect:
            continue

        fig, ax = plt.subplots()

        # Use provided bin_edges if given, otherwise let matplotlib pick
        bins = bin_edges if bin_edges else None

        if correct:
            ax.hist(
                correct,
                bins=bins,
                alpha=0.5,
                density=True,
                label="correct",
            )
        if incorrect:
            ax.hist(
                incorrect,
                bins=bins,
                alpha=0.5,
                density=True,
                label="incorrect",
            )

        ax.set_xlabel("Output length (tokens_out)")
        ax.set_ylabel("Density")
        ax.set_title(f"Length distribution for correct vs incorrect ({regime})")
        ax.legend(fontsize="small")

        _ensure_out_dir(out_dir)
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, f"length_dist_correct_incorrect_{regime}.png")
        )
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
    ap.add_argument(
        "--bins",
        default="0,8,16,32,64,128,256",
        help="Comma-separated bin edges for tokens_out, e.g. '0,8,16,32,64,128,256'",
    )
    ap.add_argument("--out-dir", default="plots_lengths")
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

    # Parse bin edges
    try:
        bin_edges = [int(x) for x in args.bins.split(",") if x.strip() != ""]
        if len(bin_edges) < 2:
            raise ValueError
    except ValueError:
        raise ValueError(f"Invalid --bins format: {args.bins}")

    df_pred = collect_predictions(run_dirs, split=args.split)
    os.makedirs(args.out_dir, exist_ok=True)
    df_pred.to_csv(os.path.join(args.out_dir, "predictions_flat.csv"), index=False)

    plot_em_vs_length_bins(df_pred, bin_edges, args.out_dir)
    plot_length_distributions_correct_incorrect(df_pred, bin_edges, args.out_dir)


if __name__ == "__main__":
    main()
