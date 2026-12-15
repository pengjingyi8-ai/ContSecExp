"""Count overlap between our frozen split and the original SONICS splits.

SONICS metadata (meta/real_songs.csv, meta/fake_songs.csv) carries the
original `split` column. We join it to our manifest by track_id and report
how many tracks of our frozen test were seen by models trained on the
official SONICS train/valid splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ORIG_SPLITS = ("train", "valid", "test")


def compute_overlap(data_root: Path) -> dict:
    manifest = pd.read_csv(
        data_root / "manifests" / "final_6000.csv",
        usecols=["track_id", "label", "source", "split"],
        dtype={"track_id": str},
    )
    real = pd.read_csv(
        data_root / "meta" / "real_songs.csv",
        usecols=["filename", "split"],
        dtype={"filename": str},
    ).rename(columns={"filename": "track_id", "split": "orig_split"})
    fake = pd.read_csv(
        data_root / "meta" / "fake_songs.csv",
        usecols=["filename", "split"],
        dtype={"filename": str},
    ).rename(columns={"filename": "track_id", "split": "orig_split"})
    orig = pd.concat([real, fake], ignore_index=True).drop_duplicates("track_id")

    merged = manifest.merge(orig, on="track_id", how="left")
    unmatched = int(merged["orig_split"].isna().sum())
    if unmatched:
        raise ValueError(f"{unmatched} manifest tracks missing original split")

    test = merged[merged["split"] == "test"]
    by_orig = {s: int((test["orig_split"] == s).sum()) for s in ORIG_SPLITS}
    seen = by_orig["train"] + by_orig["valid"]
    orig_test = test[test["orig_split"] == "test"]
    by_source = (
        pd.crosstab(test["source"], test["orig_split"])
        .reindex(columns=list(ORIG_SPLITS), fill_value=0)
    )
    return {
        "source": "manifests/final_6000.csv joined to meta/{real,fake}_songs.csv on track_id",
        "our_test_total": int(len(test)),
        "our_test_by_original_split": by_orig,
        "seen_in_original_train_or_valid": seen,
        "seen_fraction": round(seen / len(test), 6),
        "original_test_subset_total": int(len(orig_test)),
        "original_test_subset_by_source": {
            str(k): int(v) for k, v in orig_test["source"].value_counts().items()
        },
        "our_test_by_source_and_original_split": {
            str(src): {s: int(row[s]) for s in ORIG_SPLITS}
            for src, row in by_source.iterrows()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="D:/sonics")
    parser.add_argument(
        "--out",
        default="results/spec_ttra_ref/overlap_counts.json",
    )
    args = parser.parse_args()
    result = compute_overlap(Path(args.data_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
