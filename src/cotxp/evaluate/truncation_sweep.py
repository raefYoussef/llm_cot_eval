# cotxp/eval/truncation_sweep.py
from __future__ import annotations
import os
import json
import argparse
from typing import Dict, Any, List

from cotxp.configs.config import load_config
from cotxp.models.peft_loader import load_tokenizer
from cotxp.data.normalize import parse_final_from_output, answers_match


def _load_predictions(pred_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _parse_caps(arg: str) -> List[int]:
    return [int(x) for x in arg.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Same config used for eval")
    ap.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions.jsonl produced by evaluate_em (must contain gen_ids)",
    )
    ap.add_argument(
        "--caps",
        required=True,
        help="Comma-separated list of max_new_tokens caps, e.g. '16,32,64,128'",
    )
    ap.add_argument(
        "--out-json",
        required=True,
        help="Path to write truncation sweep summary JSON",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    bm = cfg["base_model"]
    tok = load_tokenizer(bm["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = _load_predictions(args.predictions)
    caps = _parse_caps(args.caps)

    # For each cap, track EM and a couple of simple stats
    results: Dict[int, Dict[str, Any]] = {
        K: {
            "cap": K,
            "count": 0,
            "em": 0.0,
            "avg_tokens_out": 0.0,
            "truncation_rate": 0.0,
        }
        for K in caps
    }

    for r in rows:
        gen_ids = r.get("gen_ids")
        if gen_ids is None:
            raise ValueError(
                "Row missing 'gen_ids'. Re-run evaluate_em after adding gen_ids to predictions."
            )

        gold_norm = r.get("gold_norm", "")
        total_len = len(gen_ids)

        for K in caps:
            stats = results[K]
            stats["count"] += 1

            # Truncate to first K tokens (or all if shorter)
            trunc_ids = gen_ids[:K]
            trunc_text = tok.decode(trunc_ids, skip_special_tokens=True)

            span, pred_norm = "", ""
            try:
                span, pred_norm = parse_final_from_output(trunc_text)
            except Exception:
                span, pred_norm = "", ""

            is_ok = bool(
                pred_norm and gold_norm and answers_match(pred_norm, gold_norm)
            )
            if is_ok:
                stats["em"] += 1

            # Approx tokens_out and truncation indicator at this cap
            eff_len = min(total_len, K)
            stats["avg_tokens_out"] += eff_len
            if total_len > K:
                stats["truncation_rate"] += 1

    # Normalize aggregates
    for K, stats in results.items():
        n = max(1, stats["count"])
        stats["em"] = stats["em"] / n
        stats["avg_tokens_out"] = stats["avg_tokens_out"] / n
        stats["truncation_rate"] = stats["truncation_rate"] / n

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config_path": args.config,
                "predictions_path": args.predictions,
                "caps": caps,
                "results": list(results.values()),
            },
            f,
            indent=2,
        )

    print(f"[ok] wrote truncation sweep to {args.out_json}")


if __name__ == "__main__":
    main()
