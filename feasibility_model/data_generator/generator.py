"""
=============================================================================
FEASIBILITY MODEL — SAMPLE GENERATOR
=============================================================================
Pipeline:
   pick domain  ->  generate slot values  ->  optionally inject a violation
   ->  build synthetic NER spans  ->  feature_extractor.extract_features
   ->  rule engine -> tag dict + flag

The generator produces sample dicts of the shape:
   {
     "features":  {feature_name: float, ...},  # 22 features
     "tags":      {tag_name: 0|1, ...},        # 10 tags
     "flag":      "feasible" | "partial" | "infeasible",
     "ner_spans": [{"entity_group": ..., "word": ...}, ...],
     "parsed":    {...},                       # canonical entities
     "meta":      {"domain": str, "violation": str|None}
   }
=============================================================================
"""

from __future__ import annotations
import random
from typing import Any, Dict, List, Optional, Tuple

from core.schema import DOMAIN_PROFILES
from feasibility_model.core.feature_extractor import extract_features
from feasibility_model.data_generator.labels import (
    derive_flag,
    label_sample,
)
from feasibility_model.data_generator import slots as S


# ---------------------------------------------------------------------------
# GENERATION CONFIG
# ---------------------------------------------------------------------------
#
# Strategy: each sample either CLEAN (realistic budget, in-season, valid
# activity etc.) or PERTURBED with a single violation drawn by weight.
# Single-violation injection keeps tag distributions clean and avoids the
# combinatorial explosion of co-firing rules.
#
# Tuned to land on roughly:
#   feasible   ~55 %  - no violations and baseline rules don't fire
#   partial    ~25 %  - one soft violation (or coincidental rule fire)
#   infeasible ~20 %  - one hard violation
#
# Probabilities below sum to PROB_VIOLATION (0.45) and represent the
# CONDITIONAL distribution among injection types.

PROB_VIOLATION: float = 0.45    # P(any violation injected)

VIOLATION_WEIGHTS: Dict[str, float] = {
    # bumped: was 0.05 → target fire rate ~10 %  (0.45 × 0.222 ≈ 0.10)
    "missing_required_info": 0.222,
    # scaled down proportionally to accommodate the two bumped entries
    "missing_budget":        0.072,
    "missing_duration":      0.072,
    "budget_too_low":        0.144,
    # bumped: was 0.10 → target fire rate ~7.5 %  (0.45 × 0.167 ≈ 0.075)
    "duration_too_short":    0.167,
    "group_too_large":       0.072,
    "season_mismatch":       0.108,
    "activity_mismatch":     0.094,
    "location_unknown":      0.049,
}
assert abs(sum(VIOLATION_WEIGHTS.values()) - 1.0) < 1e-6

# Probability that a request misses any given OPTIONAL entity even in clean
# samples (mirrors real users who don't always specify everything).
# LOCATION is never randomly dropped (every request must have somewhere
# unless the missing_required_info violation explicitly drops it).
DROP_PROBS: Dict[str, float] = {
    "DURATION":     0.15,
    "BUDGET":       0.20,
    "GROUP_SIZE":   0.25,
    "TRAVEL_TYPE":  0.18,
    "ACTIVITY":     0.45,
    "DATE":         0.45,
}


# ---------------------------------------------------------------------------
# CORE BUILDER
# ---------------------------------------------------------------------------

def _build_base_spans(domain: str) -> Dict[str, str]:
    """
    Build a baseline {entity_type: word} map for a domain.  Every entity is
    populated; later steps may drop some via DROP_PROBS or violation injection.
    """
    base: Dict[str, str] = {}
    base["LOCATION"]    = S.gen_location_for_domain(domain)
    base["DURATION"]    = S.gen_duration()
    base["BUDGET"]      = S.gen_budget()
    base["GROUP_SIZE"]  = S.gen_group_size()
    base["TRAVEL_TYPE"] = S.gen_travel_type_for_domain(domain)
    base["ACTIVITY"]    = S.gen_activity_for_domain(domain)
    base["DATE"]        = S.gen_date()
    return base


def _drop_entities(spans: Dict[str, str], drop_probs: Dict[str, float]) -> List[str]:
    """Mutates ``spans`` in place; returns list of dropped entity types."""
    dropped: List[str] = []
    for etype, p in drop_probs.items():
        if etype in spans and random.random() < p:
            del spans[etype]
            dropped.append(etype)
    return dropped


def _coherence_pass(spans: Dict[str, str], skip: set) -> None:
    """
    Make every retained entity coherent with the destination so the rule
    engine fires AT MOST one tag (the one we are deliberately injecting).

    ``skip`` is the set of dimensions that we explicitly do NOT clean up,
    because they are the ones being deliberately violated.

    Coherence rules:
      - DURATION : ensure >= destination min_days
      - DATE     : pick a month inside destination BEST_MONTHS
      - ACTIVITY : pick from destination's available activities
      - BUDGET   : scale to destination cost tier (run last — depends on
                   final DURATION + GROUP_SIZE)
      - GROUP_SIZE +  TRAVEL_TYPE : ensure group <= travel_type cap
    """
    from feasibility_model.core.feature_extractor import (
        parse_duration, parse_group_size, parse_travel_type,
    )
    from feasibility_model.core.knowledge_base import (
        AVAILABLE_ACTIVITIES, BEST_MONTHS, MIN_DAYS, TRAVEL_TYPE_MAX_GROUP,
        UNIVERSAL_ACTIVITIES, get_max_group_size, normalize_location,
    )

    if "LOCATION" not in spans:
        return
    canonical = normalize_location(spans["LOCATION"])

    # ---- DURATION coherence ----------------------------------------
    if "DURATION" not in skip and "DURATION" in spans:
        min_d = MIN_DAYS.get(canonical, 2)
        cur   = parse_duration(spans["DURATION"]) or 0
        if cur < min_d:
            target = random.randint(min_d, min_d + 5)
            spans["DURATION"] = f"{target} days"

    # ---- DATE coherence --------------------------------------------
    if "DATE" not in skip and "DATE" in spans:
        best = BEST_MONTHS.get(canonical)
        if best:
            from feasibility_model.data_generator.slots import _INT_TO_WORD  # noqa: F401
            _FULL_MONTH = {
                1: "January", 2: "February", 3: "March", 4: "April",
                5: "May", 6: "June", 7: "July", 8: "August",
                9: "September", 10: "October", 11: "November", 12: "December",
            }
            month_int = random.choice(sorted(best))
            name = _FULL_MONTH[month_int]
            spans["DATE"] = random.choice([name, f"in {name}", f"this {name}"])

    # ---- ACTIVITY coherence ----------------------------------------
    if "ACTIVITY" not in skip and "ACTIVITY" in spans:
        avail = AVAILABLE_ACTIVITIES.get(canonical)
        if avail:
            spans["ACTIVITY"] = random.choice(sorted(avail))

    # ---- GROUP_SIZE x TRAVEL_TYPE coherence -----------------------
    if ("GROUP_SIZE" not in skip and "TRAVEL_TYPE" not in skip
            and "GROUP_SIZE" in spans and "TRAVEL_TYPE" in spans):
        tt_canonical, _ = parse_travel_type(spans["TRAVEL_TYPE"])
        max_g = get_max_group_size(tt_canonical)
        cur_g = parse_group_size(spans["GROUP_SIZE"]) or 0
        if cur_g > max_g:
            new_g = random.randint(1, max_g)
            spans["GROUP_SIZE"] = f"{new_g} people" if new_g > 1 else "solo"

    # ---- BUDGET coherence (last; depends on final DURATION/GROUP) ---
    if "BUDGET" not in skip and "BUDGET" in spans:
        dur = parse_duration(spans.get("DURATION", "")) or 5
        grp = parse_group_size(spans.get("GROUP_SIZE", "")) or 2
        spans["BUDGET"] = S.gen_budget_realistic_for(
            spans["LOCATION"], dur, grp,
        )


# Map violation type -> dimensions to leave untouched during coherence pass
_VIOLATION_TO_SKIP: Dict[str, set] = {
    "missing_required_info": set(),                # nothing left to clean
    "missing_budget":        {"BUDGET", "LOCATION"},
    "missing_duration":      {"DURATION", "DATE"},
    "budget_too_low":        {"BUDGET"},
    "duration_too_short":    {"DURATION", "LOCATION"},
    "group_too_large":       {"GROUP_SIZE", "TRAVEL_TYPE"},
    "season_mismatch":       {"DATE"},
    "activity_mismatch":     {"ACTIVITY"},
    "location_unknown":      {"LOCATION"},
}


def _apply_violation(spans: Dict[str, str], v_type: str) -> bool:
    """Mutate spans in place to introduce the requested violation.
    Returns True if the injection succeeded."""

    if v_type == "missing_required_info":
        # Drop everything except DATE (so entity_count < 2 reliably)
        keep = "DATE"
        for k in list(spans.keys()):
            if k != keep:
                del spans[k]
        return True

    if v_type == "missing_budget":
        # Force expensive destination + drop budget
        spans["LOCATION"] = random.choice([
            "the Maldives", "Dubai", "Paris", "London",
            "Bora Bora", "Iceland", "Zurich", "Switzerland",
        ])
        spans.pop("BUDGET", None)
        return True

    if v_type == "missing_duration":
        # Drop both DURATION and DATE
        spans.pop("DURATION", None)
        spans.pop("DATE", None)
        return True

    if v_type == "budget_too_low":
        if "LOCATION" not in spans:
            spans["LOCATION"] = S.gen_location()
        spans["BUDGET"]   = S.gen_budget_too_low_for(spans["LOCATION"])
        # ensure DURATION + GROUP_SIZE present so the rule can fire
        if "DURATION" not in spans:
            spans["DURATION"] = S.gen_duration()
        if "GROUP_SIZE" not in spans:
            spans["GROUP_SIZE"] = S.gen_group_size()
        return True

    if v_type == "duration_too_short":
        # Pick a destination that demands many days, then short duration
        spans["LOCATION"] = random.choice([
            "New Zealand", "Patagonia", "Japan", "Vietnam", "Iceland",
            "Southeast Asia", "Scandinavia", "South Africa", "Australia",
            "Nepal", "India", "Argentina",
        ])
        spans["DURATION"] = S.gen_duration_too_short_for(spans["LOCATION"])
        return True

    if v_type == "group_too_large":
        # Force small-group travel type + huge group
        spans["TRAVEL_TYPE"] = random.choice([
            "honeymoon", "romantic", "solo travel", "wellness", "business",
        ])
        spans["GROUP_SIZE"]  = S.gen_group_too_large()
        return True

    if v_type == "season_mismatch":
        if "LOCATION" not in spans:
            spans["LOCATION"] = S.gen_location()
        bad_date = S.gen_season_mismatch_for(spans["LOCATION"])
        if bad_date is None:
            return False
        spans["DATE"] = bad_date
        return True

    if v_type == "activity_mismatch":
        if "LOCATION" not in spans:
            spans["LOCATION"] = S.gen_location()
        bad_act = S.gen_activity_mismatch_for(spans["LOCATION"])
        if bad_act is None:
            return False
        spans["ACTIVITY"] = bad_act
        return True

    if v_type == "location_unknown":
        spans["LOCATION"] = S.gen_unknown_location()
        return True

    return False


def _spans_to_ner_output(spans: Dict[str, str]) -> List[Dict[str, str]]:
    """Format the spans dict as a NER pipeline-compatible list."""
    return [
        {"entity_group": etype, "word": text, "score": 1.0}
        for etype, text in spans.items()
    ]


# ---------------------------------------------------------------------------
# PUBLIC API
# ---------------------------------------------------------------------------

def generate_sample(
    domain: Optional[str] = None,
    violation: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Produce a single labelled sample.

    Args
    ----
    domain    : optional domain profile name; random if None.
    violation : optional violation type to force-inject; if None, a random
                set of violations is sampled from VIOLATION_PROBS.
    """
    if domain is None:
        domain = S.pick_domain()

    spans = _build_base_spans(domain)

    # Pre-injection drop pass (simulates incomplete user requests)
    _drop_entities(spans, DROP_PROBS)

    # Decide on violation (or none) BEFORE coherence so we know what to skip
    chosen_violation: Optional[str] = None
    if violation is not None:
        chosen_violation = violation
    elif random.random() < PROB_VIOLATION:
        chosen_violation = random.choices(
            list(VIOLATION_WEIGHTS.keys()),
            weights=list(VIOLATION_WEIGHTS.values()),
        )[0]

    # Coherence pass: align retained entities with the destination, skipping
    # the dimension we will later violate.
    skip_dims = _VIOLATION_TO_SKIP.get(chosen_violation, set()) if chosen_violation else set()
    _coherence_pass(spans, skip=skip_dims)

    # Apply the chosen violation
    applied: List[str] = []
    if chosen_violation:
        if _apply_violation(spans, chosen_violation):
            applied.append(chosen_violation)
            # If the violation may have swapped in a new LOCATION, re-run
            # coherence so the OTHER dimensions still match (without touching
            # the violated dimension).
            if chosen_violation in {"missing_budget", "duration_too_short"}:
                _coherence_pass(spans, skip=skip_dims | {"LOCATION"})

    # Build NER pipeline-style output and run feature extractor + rules
    ner_out  = _spans_to_ner_output(spans)
    fe       = extract_features(ner_out)
    tags     = label_sample(fe["parsed"], fe["features"])
    flag     = derive_flag(tags)

    return {
        "features":  fe["features"],
        "tags":      tags,
        "flag":      flag,
        "ner_spans": ner_out,
        "parsed":    fe["parsed"],
        "meta": {
            "domain":    domain,
            "violation": ",".join(applied) if applied else None,
        },
    }


def generate_batch(
    n: int,
    seed: Optional[int] = 42,
) -> List[Dict[str, Any]]:
    """Generate ``n`` samples with a deterministic seed."""
    if seed is not None:
        random.seed(seed)
    return [generate_sample() for _ in range(n)]


__all__ = [
    "PROB_VIOLATION", "VIOLATION_WEIGHTS", "DROP_PROBS",
    "generate_sample", "generate_batch",
]


# ---------------------------------------------------------------------------
# QUICK SANITY CHECK
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from collections import Counter
    from feasibility_model.data_generator.labels import ALL_TAGS, ALL_FLAGS

    samples = generate_batch(250, seed=42)

    print(f"\nGenerated {len(samples)} samples\n")

    flag_counts = Counter(s["flag"] for s in samples)
    print("Flag distribution:")
    for f in ALL_FLAGS:
        n = flag_counts.get(f, 0)
        pct = n / len(samples) * 100
        print(f"  {f:<12}  {n:>4}  ({pct:5.1f}%)")

    print("\nTag fire rates:")
    tag_counts = Counter()
    for s in samples:
        for t, v in s["tags"].items():
            if v:
                tag_counts[t] += 1
    for t in ALL_TAGS:
        n = tag_counts.get(t, 0)
        pct = n / len(samples) * 100
        print(f"  {t:<25}  {n:>4}  ({pct:5.1f}%)")

    print("\nSample 0:")
    s0 = samples[0]
    print(f"  spans: {s0['ner_spans']}")
    print(f"  flag : {s0['flag']}")
    print(f"  tags : {[t for t, v in s0['tags'].items() if v]}")
    print(f"  meta : {s0['meta']}")
