"""
=============================================================================
EXPORTER — flatten samples to a DataFrame, split, and write CSVs.
=============================================================================
Column layout in every output CSV:
    feat_<feature_name>   x 22       — model inputs
    tag_<tag_name>        x 10       — multi-label binary targets
    flag                              — 3-class string label
    meta_domain                       — domain profile (provenance)
    meta_violation                    — violation injected (or empty string)
    spans_json                        — raw NER spans (JSON) for debugging

Stratified split is performed on the ``flag`` column so train/val/test
preserve the same feasible/partial/infeasible ratios.
=============================================================================
"""

from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from feasibility_model.core.feature_extractor import FEATURE_ORDER
from feasibility_model.data_generator.labels import ALL_TAGS, ALL_FLAGS


FEAT_PREFIX = "feat_"
TAG_PREFIX  = "tag_"


# ---------------------------------------------------------------------------
# FLATTEN
# ---------------------------------------------------------------------------

def sample_to_row(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten one sample dict into a single CSV row."""
    row: Dict[str, Any] = {}
    for fname in FEATURE_ORDER:
        row[FEAT_PREFIX + fname] = sample["features"][fname]
    for tname in ALL_TAGS:
        row[TAG_PREFIX + tname] = sample["tags"][tname]
    row["flag"]            = sample["flag"]
    row["meta_domain"]     = sample["meta"]["domain"]
    row["meta_violation"]  = sample["meta"]["violation"] or ""
    row["spans_json"]      = json.dumps(sample["ner_spans"], ensure_ascii=False)
    return row


def samples_to_dataframe(samples: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([sample_to_row(s) for s in samples])


# ---------------------------------------------------------------------------
# STRATIFIED SPLIT (by flag)
# ---------------------------------------------------------------------------

def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    rng = random.Random(seed)

    train_parts, val_parts, test_parts = [], [], []
    for flag in ALL_FLAGS:
        bucket = df[df["flag"] == flag].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(bucket)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        train_parts.append(bucket.iloc[:n_tr])
        val_parts.append(bucket.iloc[n_tr:n_tr + n_va])
        test_parts.append(bucket.iloc[n_tr + n_va:])

    def _shuffle(parts):
        out = pd.concat(parts, axis=0).reset_index(drop=True)
        return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return _shuffle(train_parts), _shuffle(val_parts), _shuffle(test_parts)


# ---------------------------------------------------------------------------
# EXPORT
# ---------------------------------------------------------------------------

def export_single_csv(
    samples: List[Dict[str, Any]],
    out_path: Path,
) -> Path:
    df = samples_to_dataframe(samples)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def export_split_csvs(
    samples: List[Dict[str, Any]],
    out_dir: Path,
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
) -> Dict[str, Path]:
    df = samples_to_dataframe(samples)
    train_df, val_df, test_df = stratified_split(
        df, train_ratio, val_ratio, test_ratio, seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train":      out_dir / "train.csv",
        "validation": out_dir / "validation.csv",
        "test":       out_dir / "test.csv",
    }
    train_df.to_csv(paths["train"],      index=False)
    val_df.to_csv(  paths["validation"], index=False)
    test_df.to_csv( paths["test"],       index=False)
    return paths


# ---------------------------------------------------------------------------
# REPORTING
# ---------------------------------------------------------------------------

def distribution_report(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute label / tag / domain distributions for a sample list."""
    n = len(samples)
    flag_counts: Dict[str, int]  = {f: 0 for f in ALL_FLAGS}
    tag_counts:  Dict[str, int]  = {t: 0 for t in ALL_TAGS}
    domain_counts: Dict[str, int] = {}

    for s in samples:
        flag_counts[s["flag"]] += 1
        for t, v in s["tags"].items():
            if v:
                tag_counts[t] += 1
        d = s["meta"]["domain"]
        domain_counts[d] = domain_counts.get(d, 0) + 1

    return {
        "n_samples":      n,
        "flag_counts":    flag_counts,
        "flag_percent":   {k: round(v / n * 100, 2) for k, v in flag_counts.items()},
        "tag_counts":     tag_counts,
        "tag_percent":    {k: round(v / n * 100, 2) for k, v in tag_counts.items()},
        "domain_counts":  domain_counts,
    }


def print_report(report: Dict[str, Any]) -> None:
    print(f"\nGenerated {report['n_samples']} samples\n")
    print("Flag distribution:")
    for f in ALL_FLAGS:
        c = report["flag_counts"][f]
        p = report["flag_percent"][f]
        print(f"  {f:<12}  {c:>5}  ({p:5.1f}%)")
    print("\nTag fire rates:")
    for t in ALL_TAGS:
        c = report["tag_counts"][t]
        p = report["tag_percent"][t]
        print(f"  {t:<25}  {c:>5}  ({p:5.1f}%)")
    print("\nDomain distribution:")
    for d, c in sorted(report["domain_counts"].items(),
                       key=lambda kv: -kv[1]):
        print(f"  {d:<20}  {c:>5}")


__all__ = [
    "FEAT_PREFIX", "TAG_PREFIX",
    "sample_to_row", "samples_to_dataframe",
    "stratified_split",
    "export_single_csv", "export_split_csvs",
    "distribution_report", "print_report",
]
