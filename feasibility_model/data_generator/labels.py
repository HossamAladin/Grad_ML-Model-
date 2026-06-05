"""
=============================================================================
FEASIBILITY MODEL — LABEL DEFINITIONS + RULE ENGINE
=============================================================================

Defines the 10 multi-label binary tags plus the 3-class feasibility flag,
and converts a parsed-entity dict + 22-feature dict into both.

Tags
----
Completeness (3):
    missing_required_info  HARD  - too vague to plan
    missing_budget         soft  - high-cost destination, no budget given
    missing_duration       soft  - no duration AND no date given

Realism (7):
    budget_too_low         HARD  - budget_per_person_per_day < destination floor
    duration_too_short     HARD  - duration_days < destination minimum
    group_too_large        soft  - group exceeds travel-type cap
    season_mismatch        soft  - date in destination's avoid_months / not best
    activity_mismatch      soft  - activity not available at destination
    date_out_of_range      soft  - date < 3 days or > 2 years from now
    location_unknown       HARD  - location not in knowledge base

Flag derivation
---------------
    feasible       no tag fired
    partial        only soft tags fired (1-2 of them)
    infeasible     any HARD tag fired, OR >= 3 soft tags fired

NOTE: ``date_out_of_range`` is always 0 in the synthetic dataset because
training samples have no concrete current-date context.  At inference time
the production rule layer fires this tag directly when comparing the parsed
date against `datetime.now()`.  The XGBoost model learns the other 9 tags
from the synthetic data; the rule layer adds this 10th tag at runtime.
=============================================================================
"""

from __future__ import annotations
from typing import Any, Dict, List, Set


# ---------------------------------------------------------------------------
# TAG VOCABULARY
# ---------------------------------------------------------------------------

COMPLETENESS_TAGS: List[str] = [
    "missing_required_info",
    "missing_budget",
    "missing_duration",
]

REALISM_TAGS: List[str] = [
    "budget_too_low",
    "duration_too_short",
    "group_too_large",
    "season_mismatch",
    "activity_mismatch",
    "date_out_of_range",
    "location_unknown",
]

ALL_TAGS: List[str] = COMPLETENESS_TAGS + REALISM_TAGS
NUM_TAGS: int = len(ALL_TAGS)

# Hard tags = always render the request infeasible
HARD_TAGS: Set[str] = {
    "budget_too_low",
    "duration_too_short",
    "location_unknown",
}
SOFT_TAGS: Set[str] = set(ALL_TAGS) - HARD_TAGS


# ---------------------------------------------------------------------------
# FLAG VOCABULARY
# ---------------------------------------------------------------------------

FLAG_FEASIBLE:    str = "feasible"
FLAG_PARTIAL:     str = "partial"
FLAG_INFEASIBLE:  str = "infeasible"

ALL_FLAGS: List[str] = [FLAG_FEASIBLE, FLAG_PARTIAL, FLAG_INFEASIBLE]
FLAG_TO_ID: Dict[str, int] = {f: i for i, f in enumerate(ALL_FLAGS)}


# ---------------------------------------------------------------------------
# RULE ENGINE
# ---------------------------------------------------------------------------

def label_sample(parsed: Dict[str, Any], features: Dict[str, float]) -> Dict[str, int]:
    """
    Apply every feasibility rule to a single sample and return the tag dict.

    Args
    ----
    parsed   : output of ``feature_extractor.extract_features(...)["parsed"]``
    features : output of ``feature_extractor.extract_features(...)["features"]``

    Returns
    -------
    Dict[str, int]
        Keys = ALL_TAGS, values in {0, 1}.
    """
    tags: Dict[str, int] = {t: 0 for t in ALL_TAGS}

    # ─── COMPLETENESS ───────────────────────────────────────────────

    # missing_required_info: < 2 entity types in the request
    if features["entity_count"] < 2:
        tags["missing_required_info"] = 1

    # missing_budget: cost-tier 4+ destination with no budget
    if (features["has_budget"] == 0
            and features["has_location"] == 1
            and features["destination_cost_tier"] >= 4):
        tags["missing_budget"] = 1

    # missing_duration: no duration AND no date
    if features["has_duration"] == 0 and features["has_date"] == 0:
        tags["missing_duration"] = 1

    # ─── REALISM ────────────────────────────────────────────────────

    # budget_too_low: per-person-per-day below destination floor
    bppd      = features["budget_per_person_per_day"]
    min_daily = parsed.get("min_daily_budget")
    if (features["has_budget"] == 1
            and features["has_group_size"] == 1
            and features["has_duration"] == 1
            and bppd > 0
            and min_daily is not None
            and bppd < min_daily):
        tags["budget_too_low"] = 1

    # duration_too_short: feature already evaluates this
    if features["duration_destination_match"] == 0:
        tags["duration_too_short"] = 1

    # group_too_large: group_size > travel_type max
    if (features["has_group_size"] == 1
            and features["has_travel_type"] == 1):
        max_group = parsed.get("max_group_size")
        if max_group is not None and features["group_size_n"] > max_group:
            tags["group_too_large"] = 1

    # season_mismatch
    if features["season_destination_match"] == 0:
        tags["season_mismatch"] = 1

    # activity_mismatch
    if features["activity_destination_match"] == 0:
        tags["activity_mismatch"] = 1

    # location_unknown
    if features["has_location"] == 1 and features["location_known"] == 0:
        tags["location_unknown"] = 1

    # date_out_of_range: always 0 in synthetic data (rule layer at inference)
    tags["date_out_of_range"] = 0

    return tags


def derive_flag(tags: Dict[str, int]) -> str:
    """
    Convert a tag dict into the 3-class feasibility flag.

    Rules:
      - any HARD tag fired           -> infeasible
      - 3+ soft tags fired           -> infeasible
      - 1-2 soft tags only           -> partial
      - no tags fired                -> feasible
    """
    fired = [t for t, v in tags.items() if v]
    if not fired:
        return FLAG_FEASIBLE
    if any(t in HARD_TAGS for t in fired):
        return FLAG_INFEASIBLE
    if len(fired) >= 3:
        return FLAG_INFEASIBLE
    return FLAG_PARTIAL


# ---------------------------------------------------------------------------
# SELF-TEST
# ---------------------------------------------------------------------------

def _self_test() -> None:
    print("[Labels self-test] starting ...")

    # All-zero tags -> feasible
    assert derive_flag({t: 0 for t in ALL_TAGS}) == FLAG_FEASIBLE

    # One soft tag -> partial
    tags = {t: 0 for t in ALL_TAGS}
    tags["season_mismatch"] = 1
    assert derive_flag(tags) == FLAG_PARTIAL

    # Two soft tags -> partial
    tags["activity_mismatch"] = 1
    assert derive_flag(tags) == FLAG_PARTIAL

    # Three soft tags -> infeasible
    tags["group_too_large"] = 1
    assert derive_flag(tags) == FLAG_INFEASIBLE

    # Hard tag alone -> infeasible
    tags = {t: 0 for t in ALL_TAGS}
    tags["budget_too_low"] = 1
    assert derive_flag(tags) == FLAG_INFEASIBLE

    # Mixed hard+soft -> infeasible
    tags["season_mismatch"] = 1
    assert derive_flag(tags) == FLAG_INFEASIBLE

    # End-to-end via real feature extractor
    from feasibility_model.core.feature_extractor import extract_features

    # Case A: classic infeasible (Maldives, $50, 7 days, 2 ppl)
    out = extract_features([
        {"entity_group": "LOCATION",   "word": "the Maldives"},
        {"entity_group": "DURATION",   "word": "7 days"},
        {"entity_group": "BUDGET",     "word": "50 dollars"},
        {"entity_group": "GROUP_SIZE", "word": "2 people"},
    ])
    tags = label_sample(out["parsed"], out["features"])
    assert tags["budget_too_low"] == 1
    assert derive_flag(tags) == FLAG_INFEASIBLE

    # Case B: clean feasible
    out = extract_features([
        {"entity_group": "LOCATION",   "word": "Paris"},
        {"entity_group": "DURATION",   "word": "5 days"},
        {"entity_group": "BUDGET",     "word": "$3000"},
        {"entity_group": "GROUP_SIZE", "word": "2 people"},
        {"entity_group": "DATE",       "word": "in May"},
        {"entity_group": "TRAVEL_TYPE","word": "romantic"},
    ])
    tags = label_sample(out["parsed"], out["features"])
    assert sum(tags.values()) == 0
    assert derive_flag(tags) == FLAG_FEASIBLE

    # Case C: partial — season mismatch only
    out = extract_features([
        {"entity_group": "LOCATION", "word": "Bali"},
        {"entity_group": "DURATION", "word": "5 days"},
        {"entity_group": "BUDGET",   "word": "$500"},
        {"entity_group": "DATE",     "word": "January"},
    ])
    tags = label_sample(out["parsed"], out["features"])
    assert tags["season_mismatch"] == 1
    assert tags["budget_too_low"] == 0
    assert derive_flag(tags) == FLAG_PARTIAL

    # Case D: missing required info — only ACTIVITY
    out = extract_features([
        {"entity_group": "ACTIVITY", "word": "hiking"},
    ])
    tags = label_sample(out["parsed"], out["features"])
    assert tags["missing_required_info"] == 1
    assert derive_flag(tags) == FLAG_INFEASIBLE

    print("[Labels self-test] ALL ASSERTIONS PASSED")


__all__ = [
    "COMPLETENESS_TAGS", "REALISM_TAGS", "ALL_TAGS", "NUM_TAGS",
    "HARD_TAGS", "SOFT_TAGS",
    "FLAG_FEASIBLE", "FLAG_PARTIAL", "FLAG_INFEASIBLE",
    "ALL_FLAGS", "FLAG_TO_ID",
    "label_sample", "derive_flag",
]


if __name__ == "__main__":
    _self_test()
