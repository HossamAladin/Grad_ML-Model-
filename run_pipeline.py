"""
=============================================================================
PIPELINE ENTRY POINT
=============================================================================

Usage
-----
    python run_pipeline.py                    # full run with defaults
    python run_pipeline.py --n 5000           # generate 5 000 samples
    python run_pipeline.py --no-public        # skip ATIS/SNIPS
    python run_pipeline.py --validate-only    # run BIO self-tests only
    python run_pipeline.py --out datasets/my_dataset

Pipeline stages
---------------
1.  Seed everything for reproducibility.
2.  Run BIO self-tests (fast sanity check, always runs first).
3.  Generate synthetic samples.
4.  Apply balance booster for under-represented entity types.
5.  Apply paraphrase augmentation.
6.  Load and merge ATIS / SNIPS (if enabled).
7.  Validate: label sequences -> exact dedup -> near-dedup -> balance report.
8.  Stratified train / validation / test split.
9.  Export: JSONL + HuggingFace Arrow + CSV + label_map + dataset card.
=============================================================================
"""

import argparse
import sys

from core.config import CFG, seed_everything
from core.bio_labeler import _run_self_tests


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI Travel Planner -- NER Dataset Pipeline")
    p.add_argument("--n",             type=int,  default=CFG.TARGET_SAMPLES,
                   help="Target number of synthetic samples (default: %(default)s)")
    p.add_argument("--seed",          type=int,  default=CFG.SEED,
                   help="Random seed (default: %(default)s)")
    p.add_argument("--out",           type=str,  default=CFG.OUTPUT_DIR,
                   help="Output directory (default: %(default)s)")
    p.add_argument("--no-public",     action="store_true",
                   help="Skip ATIS and SNIPS loading")
    p.add_argument("--no-paraphrase", action="store_true",
                   help="Skip paraphrase augmentation")
    p.add_argument("--validate-only", action="store_true",
                   help="Run BIO self-tests only, then exit")
    p.add_argument("--formats",       nargs="+", default=["jsonl", "hf", "csv"],
                   choices=["jsonl", "hf", "csv"],
                   help="Export formats (default: all)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # -- Stage 0: BIO self-tests -------------------------------------------
    print("\n[Stage 0] Running BIO self-tests...")
    _run_self_tests()
    if args.validate_only:
        print("--validate-only flag set. Exiting.")
        sys.exit(0)

    # -- Stage 1: Seed -----------------------------------------------------
    CFG.SEED       = args.seed
    CFG.OUTPUT_DIR = args.out
    seed_everything(CFG.SEED)
    print(f"[Stage 1] Seed set to {CFG.SEED}")

    # -- Stage 2: Synthetic generation -------------------------------------
    from core.generator import generate_batch

    print(f"\n[Stage 2] Generating {args.n} synthetic samples...")
    samples = generate_batch(n=args.n, noise=True)
    print(f"          Generated: {len(samples)}")

    # -- Stage 3: Balance booster -------------------------------------------
    from core.augmentor import get_underrepresented_types, generate_targeted_batch

    under = get_underrepresented_types(samples)
    if under:
        print(f"\n[Stage 3] Under-represented entity types: {under}")
        for etype in under:
            boost_n = max(200, int(len(samples) * 0.05))
            targeted = generate_targeted_batch(etype, n=boost_n)
            samples.extend(targeted)
            print(f"          Boosted {etype} with {len(targeted)} samples")
    else:
        print("\n[Stage 3] All entity types above coverage threshold.")

    # -- Stage 4: Paraphrase augmentation ----------------------------------
    if not args.no_paraphrase:
        from core.augmentor import augment_with_paraphrase

        n_para = max(500, int(len(samples) * 0.08))
        print(f"\n[Stage 4] Paraphrase augmentation: generating {n_para} samples...")
        para_samples = augment_with_paraphrase(samples, n=n_para)
        samples.extend(para_samples)
        print(f"          Total after paraphrase: {len(samples)}")
    else:
        print("\n[Stage 4] Paraphrase augmentation skipped.")

    # -- Stage 5: Public datasets -------------------------------------------
    if not args.no_public:
        from core.public_datasets import load_all_public_samples, merge_with_dedup

        print("\n[Stage 5] Loading public datasets (ATIS + SNIPS)...")
        public_samples = load_all_public_samples()
        samples = merge_with_dedup(samples, public_samples)
    else:
        print("\n[Stage 5] Public datasets skipped (--no-public).")

    # -- Stage 6: Validate -------------------------------------------------
    from core.validator import DatasetValidator

    print(f"\n[Stage 6] Validating {len(samples)} samples...")
    validator = DatasetValidator(samples)
    report    = validator.run(verbose=True)

    if not validator.deduplicated_samples:
        print("[ERROR] No samples survived validation. Aborting.")
        sys.exit(1)

    # Emit balance warnings as actionable guidance
    if report["balance_warnings"]:
        print("[Stage 6] Balance warnings detected -- consider re-running with higher --n")

    # -- Stage 7: Stratified split ------------------------------------------
    print("\n[Stage 7] Stratified train/validation/test split...")
    splits = validator.stratified_split()
    for split_name, split_data in splits.items():
        print(f"          {split_name:<12}: {len(split_data)} samples")

    # -- Stage 8: Export ---------------------------------------------------
    from core.export import DatasetExporter

    print(f"\n[Stage 8] Exporting to: {args.out}")
    exporter = DatasetExporter(output_dir=args.out)
    paths    = exporter.export(splits=splits, formats=args.formats)

    print("\n[Pipeline] Complete.")
    print(f"           Final samples : {report['final_sample_count']}")
    print(f"           Output        : {args.out}")
    for fmt, path in paths.items():
        print(f"           {fmt:<14}: {path}")


if __name__ == "__main__":
    main()
