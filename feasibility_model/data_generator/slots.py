"""
=============================================================================
SLOT RESOLVERS
=============================================================================
Random samplers for each NER entity type, reusing the NER vocabulary in
``core/schema.py``.  Each resolver returns a string suitable for the
``"word"`` field of a synthetic NER-pipeline span.

These are used by ``generator.py`` to build the synthetic NER outputs that
get fed into the feature extractor (so the training feature distribution
matches the inference distribution exactly).
=============================================================================
"""

from __future__ import annotations
import random
from typing import List, Optional, Tuple

from core.schema import (
    LOCATIONS,
    DURATIONS,
    BUDGETS,
    GROUP_SIZES,
    TRAVEL_TYPES,
    ACTIVITIES,
    DATES,
)
from feasibility_model.core.knowledge_base import (
    AVOID_MONTHS,
    AVAILABLE_ACTIVITIES,
    BEST_MONTHS,
    COST_TIER,
    MIN_DAYS,
    MONTH_NAME_TO_INT,
    UNIVERSAL_ACTIVITIES,
    normalize_location,
)


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

# Fictional / unknown locations injected for the location_unknown rule.
UNKNOWN_LOCATIONS: List[str] = [
    "Atlantis", "Narnia", "Wakanda", "Eldorado", "Shangri-La",
    "Westeros", "Middle Earth", "Cimmeria", "Hyrule", "Avalon",
    "Krypton", "Pandora", "Naboo", "Endor",
    "Lusitania",         # extinct names that aren't in our KB
    "Nowhereland", "Ulthar", "Lemuria",
]

_INT_TO_WORD = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
}


# ---------------------------------------------------------------------------
# LOCATION
# ---------------------------------------------------------------------------

ALL_LOCATIONS_FLAT: List[str] = (
    LOCATIONS["city"]
    + LOCATIONS["country"]
    + ["the " + r if not r.startswith("the ") else r for r in LOCATIONS["region"]]
)

def gen_location() -> str:
    """Pick a known LOCATION (city / country / region with article)."""
    return random.choice(ALL_LOCATIONS_FLAT)


def gen_unknown_location() -> str:
    """Pick a location guaranteed to be missing from the knowledge base."""
    return random.choice(UNKNOWN_LOCATIONS)


# ---------------------------------------------------------------------------
# DURATION
# ---------------------------------------------------------------------------

def gen_duration() -> str:
    """Pick a DURATION span like ``"7 days"`` / ``"a week"`` / ``"overnight"``."""
    pool_key = random.choices(
        ["days", "nights", "weeks", "shorthand"],
        weights=[40, 15, 25, 20],
    )[0]
    pool = DURATIONS[pool_key]
    item = random.choice(pool)
    return " ".join(item)


def gen_duration_too_short_for(location: str) -> str:
    """
    Force a duration string that is strictly shorter than the destination's
    minimum stay requirement.

    Always returns a numeric day form (``"N day"`` / ``"N days"``) so the
    feature extractor's ``parse_duration`` reliably converts it to an integer
    that the rule engine can compare against ``MIN_DAYS``.
    """
    min_d = MIN_DAYS.get(normalize_location(location), 4)
    # Always at least 1 below minimum; cap target at (min_d - 1)
    ceiling = max(1, min_d - 1)
    n = random.randint(1, ceiling)
    return "1 day" if n == 1 else f"{n} days"


# ---------------------------------------------------------------------------
# BUDGET
# ---------------------------------------------------------------------------

def gen_budget() -> str:
    """Pick a normal BUDGET span. Mix of currencies + vague phrasings."""
    pool_key = random.choices(
        ["usd", "eur", "gbp", "vague"],
        weights=[55, 18, 12, 15],
    )[0]
    item = random.choice(BUDGETS[pool_key])
    # USD pool already mixes prefix/suffix forms
    if pool_key == "usd" and item[1] == "$":
        return f"${item[0]}"
    return f"{item[0]} {item[1]}"


def gen_budget_realistic_for(
    location: str,
    duration_days: int,
    group_size: int,
) -> str:
    """
    Generate a budget that COMFORTABLY satisfies the destination's daily
    minimum  (1.3x – 3.5x the floor) so the rule engine does not fire
    ``budget_too_low`` on a clean sample.
    """
    from feasibility_model.core.knowledge_base import get_min_daily_budget_usd
    min_daily   = get_min_daily_budget_usd(location)
    multiplier  = random.uniform(1.3, 3.5)
    total_usd   = int(min_daily * multiplier * max(1, duration_days) * max(1, group_size))
    # Round to a clean number
    if total_usd > 5000:
        total_usd = round(total_usd / 500) * 500
    elif total_usd > 1000:
        total_usd = round(total_usd / 100) * 100
    else:
        total_usd = round(total_usd / 50) * 50
    form = random.choice(["$", "dollars", "USD"])
    if form == "$":
        return f"${total_usd}"
    return f"{total_usd} {form}"


def gen_budget_too_low_for(location: str) -> str:
    """
    Generate a budget that is unrealistically low for the destination so the
    rule engine fires ``budget_too_low``.  We aim for total budget < 50% of
    (min_daily * group_size * duration_days).  The caller passes in the
    destination only; downstream the generator will choose a normal duration
    and group, so we just pick a small absolute USD amount based on tier.
    """
    tier = COST_TIER.get(normalize_location(location), 3)
    if tier >= 4:                           # luxury / very expensive
        amount = random.choice([50, 100, 200, 300])
    elif tier == 3:                         # mid-range
        amount = random.choice([30, 50, 100])
    else:                                   # cheap / budget-friendly
        amount = random.choice([10, 20, 30, 50])
    form = random.choice(["$", " dollars", " USD"])
    return f"${amount}" if form == "$" else f"{amount}{form}"


# ---------------------------------------------------------------------------
# GROUP SIZE
# ---------------------------------------------------------------------------

def gen_group_size() -> str:
    """Pick a normal GROUP_SIZE span."""
    pool_key = random.choices(["numeric", "implied"], weights=[78, 22])[0]
    item = random.choice(GROUP_SIZES[pool_key])
    return " ".join(item)


def gen_group_too_large() -> str:
    """Force a large group (15-30) so honeymoon/romantic etc. fail the cap."""
    n = random.randint(15, 30)
    unit = random.choice(["people", "travelers", "guests"])
    return f"{n} {unit}"


# ---------------------------------------------------------------------------
# TRAVEL TYPE
# ---------------------------------------------------------------------------

def gen_travel_type() -> str:
    return random.choice(TRAVEL_TYPES)


# ---------------------------------------------------------------------------
# ACTIVITY
# ---------------------------------------------------------------------------

def gen_activity() -> str:
    return random.choice(ACTIVITIES)


def gen_activity_mismatch_for(location: str) -> Optional[str]:
    """
    Return an activity that is incompatible with the given location, or
    ``None`` if no incompatibility can be constructed (unknown destination
    or destination accepts every activity in our list).
    """
    canonical = normalize_location(location)
    available = AVAILABLE_ACTIVITIES.get(canonical)
    if available is None:
        return None
    incompatibles = [
        a for a in ACTIVITIES
        if a not in available and a not in UNIVERSAL_ACTIVITIES
    ]
    if not incompatibles:
        return None
    return random.choice(incompatibles)


# ---------------------------------------------------------------------------
# DATE
# ---------------------------------------------------------------------------

def gen_date() -> str:
    """Pick a normal DATE span (month / season / relative)."""
    pool_key = random.choices(
        ["months", "seasons", "relative"],
        weights=[55, 25, 20],
    )[0]
    if pool_key == "months":
        prefix = random.choice(["", "in ", "this ", "next "])
        return f"{prefix}{random.choice(DATES['months'])}".strip()
    if pool_key == "seasons":
        prefix = random.choice(["", "in ", "this ", "next "])
        return f"{prefix}{random.choice(DATES['seasons'])}".strip()
    return random.choice(DATES["relative"])


def gen_season_mismatch_for(location: str) -> Optional[str]:
    """
    Return a DATE phrase whose months lie inside the destination's
    AVOID_MONTHS (or strictly outside its BEST_MONTHS when AVOID is empty).
    Returns ``None`` if no temporal mismatch can be constructed.
    """
    canonical = normalize_location(location)
    avoid = AVOID_MONTHS.get(canonical)
    best  = BEST_MONTHS.get(canonical)

    bad_months = set(avoid) if avoid else set()
    if not bad_months and best is not None:
        bad_months = set(range(1, 13)) - set(best)
    if not bad_months:
        return None

    month_int = random.choice(sorted(bad_months))
    _FULL_MONTH = {
        1: "January", 2: "February", 3: "March", 4: "April", 5: "May",
        6: "June", 7: "July", 8: "August", 9: "September",
        10: "October", 11: "November", 12: "December",
    }
    name = _FULL_MONTH[month_int]
    return random.choice([name, f"in {name}", f"this {name}"])


# ---------------------------------------------------------------------------
# DOMAIN PROFILES (for biased sampling)
# ---------------------------------------------------------------------------

# Reuse the same domain profile names as the NER generator but specialised
# for raw entity sampling (no sentence templates).
from core.schema import DOMAIN_PROFILES


def pick_domain() -> str:
    """Sample a domain profile name uniformly."""
    return random.choice(list(DOMAIN_PROFILES.keys()))


def gen_location_for_domain(domain: str) -> str:
    """Pick a location biased toward the domain's typical destinations."""
    profile = DOMAIN_PROFILES.get(domain, {})
    pool = profile.get("locations", [])
    if pool and random.random() < 0.7:
        return random.choice(pool)
    return gen_location()


def gen_travel_type_for_domain(domain: str) -> str:
    profile = DOMAIN_PROFILES.get(domain, {})
    pool = profile.get("travel_types", [])
    if pool and random.random() < 0.85:
        return random.choice(pool)
    return gen_travel_type()


def gen_activity_for_domain(domain: str) -> str:
    profile = DOMAIN_PROFILES.get(domain, {})
    pool = profile.get("activities", [])
    if pool and random.random() < 0.7:
        return random.choice(pool)
    return gen_activity()


__all__ = [
    "ALL_LOCATIONS_FLAT", "UNKNOWN_LOCATIONS",
    "gen_location", "gen_unknown_location",
    "gen_duration", "gen_duration_too_short_for",
    "gen_budget", "gen_budget_realistic_for", "gen_budget_too_low_for",
    "gen_group_size", "gen_group_too_large",
    "gen_travel_type", "gen_activity", "gen_activity_mismatch_for",
    "gen_date", "gen_season_mismatch_for",
    "pick_domain",
    "gen_location_for_domain", "gen_travel_type_for_domain",
    "gen_activity_for_domain",
]
