# cotxp/utils/preprocess.py
from __future__ import annotations
import argparse
import time
from datasets import load_dataset
from cotxp.data.adapters.gsm8k import split_gsm8k_train_dev, extract_gsm8k_fields
from cotxp.data.adapters.svamp import extract_svamp_fields
from cotxp.data.adapters.asdiv import extract_asdiv_fields
from cotxp.data.utils import write_jsonl, write_json, sha1_of, hist_lengths


def process_gsm8k(out_root: str, seed: int = 42) -> str:
    """
       ### Function: process_gsm8k
       Build train/dev/test JSONL with manifest
    return hash.
    """
    ds = load_dataset("openai/gsm8k", "main")
    tr_raw, dv_raw = split_gsm8k_train_dev(ds, 0.10, seed)
    te_raw = list(ds["test"])
    tr = [extract_gsm8k_fields(x) for x in tr_raw]
    dv = [extract_gsm8k_fields(x) for x in dv_raw]
    te = [extract_gsm8k_fields(x) for x in te_raw]
    meta = {"dataset": "gsm8k", "hf_repo": "openai/gsm8k", "split_seed": seed}
    dhash = sha1_of({"meta": meta, "counts": [len(tr), len(dv), len(te)]})
    base = f"{out_root}/gsm8k/processed/{dhash}"
    write_jsonl(f"{base}/train.jsonl", tr)
    write_jsonl(f"{base}/dev.jsonl", dv)
    write_jsonl(f"{base}/test.jsonl", te)
    hq = hist_lengths(tr + dv + te, "question", [0, 10, 20, 40, 80])
    write_json(
        f"{base}/dataset_manifest.json",
        {
            "meta": meta,
            "hash": dhash,
            "counts": {"train": len(tr), "dev": len(dv), "test": len(te)},
            "hists": {"question_tokens": hq},
        },
    )
    return dhash


def process_svamp(out_root: str) -> str:
    """
    ### Function: process_svamp
    Build eval-only JSONL + manifest
    return hash.
    """
    ds = load_dataset("ChilleD/SVAMP")  # alt mirrors exist
    te_raw = list(ds["test"] if "test" in ds else ds["train"])
    te = [extract_svamp_fields(x) for x in te_raw]
    meta = {"dataset": "svamp", "hf_repo": "ChilleD/SVAMP"}
    dhash = sha1_of({"meta": meta, "count": len(te)})
    base = f"{out_root}/svamp/processed/{dhash}"
    write_jsonl(f"{base}/test.jsonl", te)
    write_json(
        f"{base}/dataset_manifest.json",
        {"meta": meta, "hash": dhash, "counts": {"test": len(te)}},
    )
    return dhash


def process_asdiv(out_root: str) -> str:
    """
    ### Function: process_asdiv
    Build eval-only JSONL + manifest
    return hash.
    """
    ds = load_dataset("EleutherAI/asdiv")  # some variants may differ
    te_raw = list(ds["test"] if "test" in ds else ds["validation"])
    te = [extract_asdiv_fields(x) for x in te_raw]
    meta = {"dataset": "asdiv", "hf_repo": "EleutherAI/asdiv"}
    dhash = sha1_of({"meta": meta, "count": len(te)})
    base = f"{out_root}/asdiv/processed/{dhash}"
    write_jsonl(f"{base}/test.jsonl", te)
    write_json(
        f"{base}/dataset_manifest.json",
        {"meta": meta, "hash": dhash, "counts": {"test": len(te)}},
    )
    return dhash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--datasets", nargs="+", default=["gsm8k", "svamp", "asdiv"])
    args = ap.parse_args()
    t0 = time.time()
    hashes = {}
    if "gsm8k" in args.datasets:
        hashes["gsm8k"] = process_gsm8k(args.out_root, args.seed)
    if "svamp" in args.datasets:
        hashes["svamp"] = process_svamp(args.out_root)
    if "asdiv" in args.datasets:
        hashes["asdiv"] = process_asdiv(args.out_root)
    write_json(
        f"{args.out_root}/processed_index.json",
        {"hashes": hashes, "seconds": round(time.time() - t0, 2)},
    )
    print("[OK] processed:", hashes)


if __name__ == "__main__":
    main()
