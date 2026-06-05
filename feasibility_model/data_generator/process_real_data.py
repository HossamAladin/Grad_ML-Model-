"""
=============================================================================
REAL DATA PROCESSOR + MERGER
=============================================================================
Processes hotel_bookings.csv and Hotel Reservations.csv into the same
21-column schema as the synthetic feasibility dataset, then merges
everything into final train/val/test splits.

Column layout (19 after dropping date_out_of_range):
  duration_days, group_size, budget_usd,
  avg_daily_cost_usd, estimated_total_cost, budget_ratio,
  location_tier, travel_type_encoded, is_peak_season,
  feasibility_label,
  tag_missing_required_info, tag_missing_budget, tag_missing_duration,
  tag_budget_too_low, tag_duration_too_short, tag_group_too_large,
  tag_season_mismatch, tag_activity_mismatch, tag_location_unknown
=============================================================================
"""

from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------

DATA_DIR        = Path("feasibility_model/data")
SYNTH_TRAIN     = DATA_DIR / "final_dataset/train.csv"
SYNTH_VAL       = DATA_DIR / "final_dataset/validation.csv"
SYNTH_TEST      = DATA_DIR / "final_dataset/test.csv"
HOTEL_BOOK      = DATA_DIR / "hotel_bookings.csv"
HOTEL_RES       = DATA_DIR / "Hotel Reservations.csv"

OUT_TRAIN       = DATA_DIR / "final_dataset/train.csv"
OUT_VAL         = DATA_DIR / "final_dataset/validation.csv"
OUT_TEST        = DATA_DIR / "final_dataset/test.csv"

# ---------------------------------------------------------------------------
# SCHEMA
# ---------------------------------------------------------------------------

TAG_COLS = [
    "tag_missing_required_info",
    "tag_missing_budget",
    "tag_missing_duration",
    "tag_budget_too_low",
    "tag_duration_too_short",
    "tag_group_too_large",
    "tag_season_mismatch",
    "tag_activity_mismatch",
    "tag_location_unknown",
]

FINAL_COLS = [
    "duration_days", "group_size", "budget_usd",
    "avg_daily_cost_usd", "estimated_total_cost", "budget_ratio",
    "location_tier", "travel_type_encoded", "is_peak_season",
    "feasibility_label",
] + TAG_COLS

# ---------------------------------------------------------------------------
# LOOKUP TABLES
# ---------------------------------------------------------------------------

TIER_1_CODES = {
    "THA","VNM","KHM","LAO","IDN","NPL","IND","MAR","EGY","GEO","ALB","BOL","BGD",
}
TIER_3_CODES = {
    "FRA","ITA","GBR","DEU","CHE","NOR","SWE","DNK","JPN","SGP","AUS","NZL",
    "USA","CAN","MDV","ISL",
}

PEAK_MONTHS = {6, 7, 8, 12}

MONTH_NAME_TO_INT = {
    "january":1,"february":2,"march":3,"april":4,"may":5,"june":6,
    "july":7,"august":8,"september":9,"october":10,"november":11,"december":12,
}

# market_segment → travel_type_encoded
MARKET_SEG_ENC = {
    "Aviation": 0, "Complementary": 0,
    "Direct": 1, "Corporate": 1, "Online TA": 1, "Offline TA": 1,
    "Groups": 1, "Undefined": 1,
}

# Synthetic feat_travel_type_id → travel_type_encoded
SYNTH_TT_ENC = {
    -1: 1,   # unknown → standard
     0: 2,   # honeymoon → luxury
     1: 2,   # romantic → luxury
     2: 1,   # adventure → standard
     3: 0,   # backpacking → budget
     4: 2,   # luxury → luxury
     5: 0,   # budget-friendly → budget
     6: 1,   # family → standard
     7: 1,   # business → standard
     8: 1,   # cultural → standard
     9: 1,   # historical → standard
    10: 1,   # food → standard
    11: 1,   # beach → standard
    12: 0,   # hiking → budget
    13: 1,   # nature → standard
    14: 1,   # nightlife → standard
    15: 1,   # shopping → standard
    16: 2,   # wellness → luxury
    17: 1,   # eco → standard
    18: 0,   # road trip → budget
    19: 2,   # cruise → luxury
    20: 0,   # solo travel → budget
    21: 1,   # educational → standard
    22: 1,   # spiritual → standard
    23: 0,   # volunteer → budget
    24: 1,   # photography → standard
}

# Synthetic feat_destination_cost_tier (1-5) → location_tier (1-3)
def synth_to_tier3(t: float) -> int:
    t = int(t)
    if t <= 2: return 1
    if t == 3: return 2
    return 3


def country_to_tier(code: str) -> int:
    code = str(code).upper().strip()
    if code in TIER_1_CODES: return 1
    if code in TIER_3_CODES: return 3
    return 2


def _avg_daily_cost(tier: int) -> float:
    """Draw a single avg daily cost (per person) for a given tier."""
    if tier == 1: return random.uniform(20, 45)
    if tier == 3: return random.uniform(130, 300)
    return random.uniform(50, 120)


def _avg_daily_cost_series(tier_series: pd.Series) -> pd.Series:
    """Vectorised version using numpy for reproducibility."""
    tiers = tier_series.values
    costs = np.where(
        tiers == 1, np.random.uniform(20,  45,  len(tiers)),
        np.where(
            tiers == 3, np.random.uniform(130, 300, len(tiers)),
                        np.random.uniform(50,  120, len(tiers)),
        )
    )
    return pd.Series(costs, index=tier_series.index)


# ---------------------------------------------------------------------------
# SYNTHETIC PROCESSOR (works on in-memory DataFrames from the generator)
# ---------------------------------------------------------------------------

def process_synthetic_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a raw synthetic DataFrame (feat_* columns from the generator)
    into the 19-column final schema.

    Rows where duration or group were never extracted (entity = 0) are kept
    with a floor of 1 so budget_ratio stays finite and their tag signals
    (e.g. missing_required_info) are preserved in the merged dataset.
    """
    df = df.copy()

    # Floor at 1 instead of dropping — preserves missing-entity rows
    df["feat_duration_days"] = df["feat_duration_days"].clip(lower=1)
    df["feat_group_size_n"]  = df["feat_group_size_n"].clip(lower=1)

    out = pd.DataFrame(index=df.index)
    out["duration_days"]       = df["feat_duration_days"].astype(int)
    out["group_size"]          = df["feat_group_size_n"].astype(int)
    out["budget_usd"]          = df["feat_budget_usd"].clip(lower=0).astype(float)
    out["location_tier"]       = df["feat_destination_cost_tier"].apply(synth_to_tier3)
    out["travel_type_encoded"] = df["feat_travel_type_id"].apply(
                                    lambda x: SYNTH_TT_ENC.get(int(x), 1))
    out["is_peak_season"]      = df["feat_season_destination_match"].apply(
                                    lambda x: 1 if x == 1.0 else 0)
    out["feasibility_label"]   = df["flag"]

    out["avg_daily_cost_usd"]   = _avg_daily_cost_series(out["location_tier"])
    out["estimated_total_cost"] = (
        out["duration_days"] * out["group_size"] * out["avg_daily_cost_usd"]
    )
    out["budget_ratio"] = (
        out["budget_usd"] / out["estimated_total_cost"].clip(lower=1.0)
    ).clip(upper=5.0)

    for tc in TAG_COLS:
        out[tc] = df[tc].astype(int)

    return out[FINAL_COLS].dropna().reset_index(drop=True)


def get_synthetic_splits() -> tuple:
    """
    Regenerate synthetic data in-memory from the generator (seed=42, n=6000)
    and return (train_df, val_df, test_df) in the raw feat_* format.

    Fully idempotent — does not depend on any on-disk file being in a
    specific column format.
    """
    from feasibility_model.data_generator.generator import generate_batch
    from feasibility_model.data_generator.exporter import (
        samples_to_dataframe, stratified_split,
    )
    print("  Regenerating 6,000 synthetic samples (seed=42) ...")
    samples = generate_batch(6000, seed=42)
    full_df = samples_to_dataframe(samples)
    train_df, val_df, test_df = stratified_split(full_df, seed=42)
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# LABELING HELPERS (REAL DATA)
# ---------------------------------------------------------------------------

def _zero_tags() -> dict:
    return {tc: 0 for tc in TAG_COLS}


def _make_three_variants(base_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each base row (a confirmed booking = feasible), produce three rows:
      feasible   — budget_usd = estimated_total_cost, budget_ratio = 1.0
      partial    — budget_usd = 0.65–0.85 × estimated_total_cost
      infeasible — budget_usd = 0.25–0.60 × estimated_total_cost
    """
    n = len(base_df)
    rng = np.random.default_rng(42)

    # ---- FEASIBLE ----
    feas = base_df.copy()
    feas["budget_usd"]        = feas["estimated_total_cost"]
    feas["budget_ratio"]      = 1.0
    feas["feasibility_label"] = "feasible"
    for tc in TAG_COLS:
        feas[tc] = 0

    # ---- PARTIAL ----
    part_ratios = rng.uniform(0.65, 0.85, n)
    part = base_df.copy()
    part["budget_usd"]        = part["estimated_total_cost"] * part_ratios
    part["budget_ratio"]      = part_ratios
    part["feasibility_label"] = "partial"
    for tc in TAG_COLS:
        part[tc] = 0
    part["tag_budget_too_low"] = 1

    # ---- INFEASIBLE ----
    inf_ratios = rng.uniform(0.25, 0.60, n)
    inf_ = base_df.copy()
    inf_["budget_usd"]        = inf_["estimated_total_cost"] * inf_ratios
    inf_["budget_ratio"]      = inf_ratios
    inf_["feasibility_label"] = "infeasible"
    for tc in TAG_COLS:
        inf_[tc] = 0
    inf_["tag_budget_too_low"]          = 1
    inf_["tag_missing_required_info"]   = (inf_["group_size"] > 4).astype(int)
    inf_["tag_group_too_large"]         = (inf_["group_size"] > 5).astype(int)

    combined = pd.concat([feas, part, inf_], ignore_index=True)
    return combined[FINAL_COLS]


# ---------------------------------------------------------------------------
# DATASET 1: hotel_bookings.csv
# ---------------------------------------------------------------------------

def process_hotel_bookings(path: Path, n_sample: int = 3000) -> pd.DataFrame:
    print(f"  Loading {path.name} ...")
    raw = pd.read_csv(path)

    # Column derivation
    raw["children"] = raw["children"].fillna(0)
    raw["duration_days"]        = raw["stays_in_weekend_nights"] + raw["stays_in_week_nights"]
    raw["group_size"]           = (raw["adults"] + raw["children"]).astype(int)
    raw["avg_daily_cost_usd"]   = raw["adr"].astype(float)
    raw["location_tier"]        = raw["country"].apply(country_to_tier)
    raw["travel_type_encoded"]  = raw["market_segment"].map(MARKET_SEG_ENC).fillna(1).astype(int)
    raw["is_peak_season"]       = (
        raw["arrival_date_month"].str.lower()
            .map(MONTH_NAME_TO_INT)
            .fillna(0).astype(int)
            .isin(PEAK_MONTHS).astype(int)
    )

    # Filters
    raw = raw[
        (raw["duration_days"] > 0)
        & (raw["group_size"] > 0)
        & (raw["avg_daily_cost_usd"] > 0)
        & (raw["avg_daily_cost_usd"] <= 1500)
    ].copy()

    print(f"  Rows after filtering: {len(raw):,}")

    sampled = raw.sample(n=min(n_sample, len(raw)), random_state=42)
    print(f"  Sampled: {len(sampled):,} rows")

    # Build base frame
    base = pd.DataFrame()
    base["duration_days"]        = sampled["duration_days"].astype(int).values
    base["group_size"]           = sampled["group_size"].astype(int).values
    base["avg_daily_cost_usd"]   = sampled["avg_daily_cost_usd"].values
    base["estimated_total_cost"] = (
        base["duration_days"] * base["group_size"] * base["avg_daily_cost_usd"]
    )
    base["location_tier"]        = sampled["location_tier"].values
    base["travel_type_encoded"]  = sampled["travel_type_encoded"].values
    base["is_peak_season"]       = sampled["is_peak_season"].values
    # Placeholder columns filled during variant creation
    base["budget_usd"]           = 0.0
    base["budget_ratio"]         = 0.0
    base["feasibility_label"]    = ""
    for tc in TAG_COLS:
        base[tc] = 0

    result = _make_three_variants(base)
    result = result.dropna().reset_index(drop=True)
    print(f"  Final rows (3 variants): {len(result):,}")
    return result


# ---------------------------------------------------------------------------
# DATASET 2: Hotel Reservations.csv
# ---------------------------------------------------------------------------

ROOM_TYPE_ENC = {
    "Room_Type 1": 0, "Room_Type 2": 0,
    "Room_Type 3": 1, "Room_Type 4": 1, "Room_Type 5": 1,
    "Room_Type 6": 2, "Room_Type 7": 2,
}

def process_hotel_reservations(path: Path, n_sample: int = 2000) -> pd.DataFrame:
    print(f"  Loading {path.name} ...")
    raw = pd.read_csv(path)

    # Only confirmed bookings
    raw = raw[raw["booking_status"] == "Not_Canceled"].copy()

    raw["duration_days"]        = raw["no_of_weekend_nights"] + raw["no_of_week_nights"]
    raw["group_size"]           = (raw["no_of_adults"] + raw["no_of_children"]).astype(int)
    raw["avg_daily_cost_usd"]   = raw["avg_price_per_room"].astype(float)
    raw["location_tier"]        = 2   # mid-range hotel dataset
    raw["travel_type_encoded"]  = (
        raw["room_type_reserved"].map(ROOM_TYPE_ENC).fillna(1).astype(int)
    )
    raw["is_peak_season"]       = (
        raw["arrival_month"].astype(int).isin(PEAK_MONTHS).astype(int)
    )

    # Filters
    raw = raw[
        (raw["duration_days"] > 0)
        & (raw["group_size"] > 0)
        & (raw["avg_daily_cost_usd"] > 0)
        & (raw["avg_daily_cost_usd"] <= 1500)
    ].copy()

    print(f"  Rows after filtering: {len(raw):,}")

    sampled = raw.sample(n=min(n_sample, len(raw)), random_state=42)
    print(f"  Sampled: {len(sampled):,} rows")

    base = pd.DataFrame()
    base["duration_days"]        = sampled["duration_days"].astype(int).values
    base["group_size"]           = sampled["group_size"].astype(int).values
    base["avg_daily_cost_usd"]   = sampled["avg_daily_cost_usd"].values
    base["estimated_total_cost"] = (
        base["duration_days"] * base["group_size"] * base["avg_daily_cost_usd"]
    )
    base["location_tier"]        = sampled["location_tier"].values
    base["travel_type_encoded"]  = sampled["travel_type_encoded"].values
    base["is_peak_season"]       = sampled["is_peak_season"].values
    base["budget_usd"]           = 0.0
    base["budget_ratio"]         = 0.0
    base["feasibility_label"]    = ""
    for tc in TAG_COLS:
        base[tc] = 0

    result = _make_three_variants(base)
    result = result.dropna().reset_index(drop=True)
    print(f"  Final rows (3 variants): {len(result):,}")
    return result


# ---------------------------------------------------------------------------
# MERGE
# ---------------------------------------------------------------------------

def _report_split(name: str, df: pd.DataFrame) -> None:
    n = len(df)
    counts = df["feasibility_label"].value_counts()
    print(f"\n  {name}:")
    print(f"    Total rows: {n:,}")
    for lbl in ["feasible", "partial", "infeasible"]:
        c = counts.get(lbl, 0)
        pct = c / n * 100 if n else 0
        print(f"    {lbl:<12}: {c:>6,}  ({pct:.1f}%)")


def _warnings(df: pd.DataFrame, name: str) -> None:
    issues = []
    counts = df["feasibility_label"].value_counts(normalize=True)
    for lbl, p in counts.items():
        if p > 0.60 or p < 0.40 / 2:
            issues.append(f"Class imbalance in {name}: {lbl} = {p*100:.1f}%")
    if df.isnull().any().any():
        issues.append(f"NaN detected in {name}")
    br = df["budget_ratio"]
    if (br > 10).any():
        issues.append(f"budget_ratio > 10 detected in {name} ({(br>10).sum()} rows)")
    if (br < 0).any():
        issues.append(f"budget_ratio < 0 detected in {name} ({(br<0).sum()} rows)")
    if (df["estimated_total_cost"] == 0).any():
        issues.append(f"estimated_total_cost has zeros in {name}")
    return issues


def main() -> None:
    print("=" * 70)
    print("REAL DATA PROCESSOR + MERGER")
    print("=" * 70)

    # ── Synthetic splits (regenerated in-memory — fully idempotent) ──────
    print("\n[1/5] Processing synthetic splits ...")
    raw_tr, raw_va, raw_te = get_synthetic_splits()
    synth_train = process_synthetic_df(raw_tr)
    synth_val   = process_synthetic_df(raw_va)
    synth_test  = process_synthetic_df(raw_te)
    print(f"  Synthetic train rows: {len(synth_train):,}")
    print(f"  Synthetic val rows:   {len(synth_val):,}")
    print(f"  Synthetic test rows:  {len(synth_test):,}")

    # ── Real datasets ─────────────────────────────────────────────────────
    print("\n[2/5] Processing hotel_bookings.csv ...")
    hotel_book = process_hotel_bookings(HOTEL_BOOK, n_sample=3000)
    n_book_src = len(hotel_book)

    print("\n[3/5] Processing Hotel Reservations.csv ...")
    hotel_res  = process_hotel_reservations(HOTEL_RES, n_sample=2000)
    n_res_src  = len(hotel_res)

    # ── Merge ─────────────────────────────────────────────────────────────
    print("\n[4/5] Merging ...")
    final_train = pd.concat(
        [synth_train, hotel_book, hotel_res],
        ignore_index=True,
    )
    final_train = (
        final_train
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
        .dropna()
    )

    final_val  = synth_val.dropna().reset_index(drop=True)
    final_test = synth_test.dropna().reset_index(drop=True)

    # ── Save ──────────────────────────────────────────────────────────────
    print("\n[5/5] Saving ...")
    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    final_train.to_csv(OUT_TRAIN, index=False)
    final_val.to_csv(OUT_VAL,   index=False)
    final_test.to_csv(OUT_TEST,  index=False)
    print(f"  Saved {OUT_TRAIN}")
    print(f"  Saved {OUT_VAL}")
    print(f"  Saved {OUT_TEST}")

    # ── Report ────────────────────────────────────────────────────────────
    print("\n\n  === FINAL DATASET REPORT ===")

    _report_split("TRAIN", final_train)
    n_total = len(final_train)
    n_synth  = len(synth_train)
    print(f"    Source breakdown:")
    print(f"      From synthetic:          {n_synth:>6,} rows")
    print(f"      From hotel_bookings:     {n_book_src:>6,} rows")
    print(f"      From hotel_reservations: {n_res_src:>6,} rows")

    _report_split("VALIDATION", final_val)
    _report_split("TEST",       final_test)

    # Feature stats (train)
    print("\n  FEATURE STATS (train only):")
    for col in ["budget_ratio", "duration_days", "group_size", "budget_usd"]:
        s = final_train[col]
        print(f"    {col:<22} -> min={s.min():.2f}, max={s.max():.2f}, mean={s.mean():.2f}")

    # Warnings
    print("\n  WARNINGS:")
    all_issues = []
    for name, df in [("train", final_train), ("val", final_val), ("test", final_test)]:
        all_issues += _warnings(df, name)
    if all_issues:
        for issue in all_issues:
            print(f"    [!] {issue}")
    else:
        print("    None.")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
