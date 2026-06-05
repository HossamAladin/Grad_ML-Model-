"""
=============================================================================
CLI driver — generate the feasibility-model synthetic dataset.
=============================================================================

Two modes:

    python -m feasibility_model.data_generator.run --mode validate [--n 250]
        Generates a small batch, writes ONE CSV, prints the distribution.
        Use this to sanity-check the pipeline before scaling.

    python -m feasibility_model.data_generator.run --mode final [--n 6000]
        Generates the full dataset, stratified-splits 80/10/10, writes
        train.csv / validation.csv / test.csv, plus a JSON report.

Default output root: ``feasibility_model/data/``
=============================================================================
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from feasibility_model.data_generator.exporter import (
    distribution_report,
    export_single_csv,
    export_split_csvs,
    print_report,
)
from feasibility_model.data_generator.generator import generate_batch


DEFAULT_OUT_ROOT = Path("feasibility_model") / "data"


def main() -> int:
    parser = argparse.ArgumentParser(description="Feasibility synthetic data generator")
    parser.add_argument("--mode", choices=["validate", "final"], default="validate",
                        help="validate = small batch + single CSV; final = full split")
    parser.add_argument("--n", type=int, default=None,
                        help="number of samples (default 250 for validate, 6000 for final)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None,
                        help="output directory (default depends on mode)")
    args = parser.parse_args()

    if args.n is None:
        args.n = 250 if args.mode == "validate" else 6000

    print("=" * 70)
    print(f"FEASIBILITY DATASET GENERATOR  (mode={args.mode}, n={args.n}, seed={args.seed})")
    print("=" * 70)

    samples = generate_batch(args.n, seed=args.seed)
    report  = distribution_report(samples)
    print_report(report)

    if args.mode == "validate":
        out_dir = Path(args.out) if args.out else DEFAULT_OUT_ROOT / "validation_batch"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path  = out_dir / "validation_batch.csv"
        json_path = out_dir / "validation_batch_report.json"
        export_single_csv(samples, csv_path)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[OK] Wrote {csv_path}")
        print(f"[OK] Wrote {json_path}")
        return 0

    # final
    out_dir = Path(args.out) if args.out else DEFAULT_OUT_ROOT / "final_dataset"
    paths = export_split_csvs(samples, out_dir, seed=args.seed)
    json_path = out_dir / "dataset_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # also break down per-split
    from feasibility_model.data_generator.exporter import samples_to_dataframe
    print("\n[Split sizes]")
    for name, p in paths.items():
        import pandas as pd
        n = sum(1 for _ in open(p, "r", encoding="utf-8")) - 1   # minus header
        print(f"  {name:<11}  {n:>5}  -> {p}")
    print(f"[OK] Wrote {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
