"""
=============================================================================
FEASIBILITY MODEL — KNOWLEDGE BASE
=============================================================================

Static reference data the rule engine and feature extractor rely on.
Every constant here is the single source of truth for one knowledge axis.

Knowledge axes
--------------
  1. LOCATION_TYPE        - city / country / region (matches NER schema)
  2. COST_TIER            - 1 (cheap) ... 5 (luxury)
  3. MIN_DAYS             - destination-specific minimum trip length
  4. BEST_MONTHS          - peak-season month numbers (1-12)
  5. AVOID_MONTHS         - actively bad months (monsoon, polar night, etc.)
  6. AVAILABLE_ACTIVITIES - whitelist of activities at each destination
  7. TRAVEL_TYPE_MAX_GROUP - upper bound on group size per travel category
  8. CURRENCY_TO_USD      - static FX rates for budget normalization
  9. MIN_DAILY_BUDGET_USD - per-person-per-day floor by cost tier

Design rules
------------
- All location keys are stored in their normalized canonical form
  (lowercase, leading "the " stripped).  Always look up via
  `normalize_location()` so that NER-extracted spans match.
- Unknown destinations gracefully fall back to neutral defaults so the
  model never penalizes the user for a destination we simply do not know.
- Months are stored as integer sets (1-12) for easy intersection logic.
- Vocabulary is kept aligned with `core/schema.py` (the NER training data).
=============================================================================
"""

from __future__ import annotations
from typing import Dict, FrozenSet, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# 0.  LOCATION CANONICAL FORM
# ---------------------------------------------------------------------------

_ARTICLE_PREFIXES: Tuple[str, ...] = ("the ",)


def normalize_location(name: str) -> str:
    """
    Canonicalize a location string for lookup.

    Strips leading articles (`the `), trims, lowercases, collapses whitespace.
    Example: ``"the Maldives "`` -> ``"maldives"``.

    Returns the empty string for falsy input so callers can use it as a key
    without try/except.
    """
    if not name:
        return ""
    s = " ".join(str(name).split()).lower()
    for art in _ARTICLE_PREFIXES:
        if s.startswith(art):
            s = s[len(art):]
    return s.strip()


# ---------------------------------------------------------------------------
# 1.  LOCATION TYPE (city / country / region)
# ---------------------------------------------------------------------------
# Aligned with core/schema.py LOCATIONS buckets used by the NER training set.

_CITIES: Tuple[str, ...] = (
    # Europe
    "paris", "rome", "barcelona", "london", "amsterdam", "prague",
    "vienna", "lisbon", "athens", "budapest", "santorini", "florence",
    "venice", "zurich", "copenhagen", "dublin", "reykjavik", "havana",
    "edinburgh", "porto", "seville", "bruges", "tallinn", "riga",
    "ljubljana", "valletta", "nicosia", "dubrovnik", "split", "kotor",
    "milan", "monaco",
    # Middle East & Africa
    "dubai", "istanbul", "cairo", "marrakech", "petra", "muscat",
    "doha", "tel aviv", "beirut", "nairobi", "cape town", "tangier",
    # Asia
    "tokyo", "kyoto", "seoul", "bangkok", "bali", "siem reap",
    "hanoi", "ho chi minh city", "singapore", "kuala lumpur",
    "mumbai", "jaipur", "colombo", "tbilisi", "kathmandu", "luang prabang",
    # Americas
    "new york", "cancun", "rio de janeiro", "buenos aires",
    "mexico city", "cartagena", "medellin", "medellín", "bogota", "bogotá",
    "lima", "cusco", "la paz", "santiago", "orlando",
    # Oceania
    "sydney", "melbourne", "auckland", "queenstown",
)

_COUNTRIES: Tuple[str, ...] = (
    "italy", "france", "japan", "spain", "greece", "morocco",
    "turkey", "thailand", "portugal", "croatia", "switzerland",
    "egypt", "india", "mexico", "colombia", "iceland", "new zealand",
    "vietnam", "georgia", "jordan", "sri lanka", "peru", "indonesia",
    "malaysia", "nepal", "south africa", "argentina", "costa rica",
    "cambodia", "laos", "kenya",
)

_REGIONS: Tuple[str, ...] = (
    "tuscany", "amalfi coast", "scottish highlands", "provence",
    "cappadocia", "patagonia", "alps", "dolomites",
    "algarve", "azores", "faroe islands",
    "cotswolds", "bora bora", "maldives",
    "southeast asia", "central america", "eastern europe",
    "pacific islands", "sub-saharan africa", "scandinavia",
    "balkans", "caucasus",
    "mediterranean", "caribbean",
)

LOCATION_TYPE: Dict[str, str] = {
    **{n: "city"    for n in _CITIES},
    **{n: "country" for n in _COUNTRIES},
    **{n: "region"  for n in _REGIONS},
}

# Numeric encoding used by the feature vector
LOCATION_TYPE_ID: Dict[str, int] = {"city": 0, "country": 1, "region": 2}


def get_location_type(name: str) -> Optional[str]:
    """Return ``"city" | "country" | "region"`` or ``None`` if unknown."""
    return LOCATION_TYPE.get(normalize_location(name))


def get_location_type_id(name: str) -> int:
    """
    Return numeric encoding (0/1/2) of the location type.
    Returns ``-1`` for unknown locations so feature vectors stay int-typed.
    """
    t = get_location_type(name)
    return LOCATION_TYPE_ID.get(t, -1) if t else -1


def is_known_location(name: str) -> bool:
    """True if the destination has any entry in this knowledge base."""
    return normalize_location(name) in LOCATION_TYPE


# ---------------------------------------------------------------------------
# 2.  COST TIER  (1 = backpacker cheap, 5 = ultra-luxury)
# ---------------------------------------------------------------------------

COST_TIER: Dict[str, int] = {
    # ---- Tier 1: very cheap, low daily costs ----
    "vietnam": 1, "hanoi": 1, "ho chi minh city": 1,
    "cambodia": 1, "siem reap": 1,
    "laos": 1, "luang prabang": 1,
    "nepal": 1, "kathmandu": 1,
    "sri lanka": 1, "colombo": 1,
    "india": 1, "mumbai": 1, "jaipur": 1,
    "bolivia": 1, "la paz": 1,
    "egypt": 1, "cairo": 1,
    "morocco": 1, "marrakech": 1, "tangier": 1,
    "georgia": 1, "tbilisi": 1,
    "indonesia": 1, "bali": 1,

    # ---- Tier 2: budget-friendly ----
    "thailand": 2, "bangkok": 2,
    "malaysia": 2, "kuala lumpur": 2,
    "mexico": 2, "mexico city": 2, "cancun": 2,
    "colombia": 2, "cartagena": 2, "bogota": 2, "bogotá": 2,
    "medellin": 2, "medellín": 2,
    "peru": 2, "lima": 2, "cusco": 2,
    "argentina": 2, "buenos aires": 2,
    "turkey": 2, "istanbul": 2, "cappadocia": 2,
    "jordan": 2, "petra": 2,
    "balkans": 2, "split": 2, "kotor": 2,
    "eastern europe": 2, "prague": 2, "budapest": 2,
    "tallinn": 2, "riga": 2, "ljubljana": 2,
    "portugal": 2, "lisbon": 2, "porto": 2,
    "havana": 2,
    "kenya": 2, "nairobi": 2,
    "sub-saharan africa": 2,
    "south africa": 2, "cape town": 2,

    # ---- Tier 3: mid-range ----
    "italy": 3, "rome": 3, "florence": 3, "milan": 3, "tuscany": 3, "amalfi coast": 3,
    "spain": 3, "barcelona": 3, "seville": 3,
    "greece": 3, "athens": 3, "santorini": 3,
    "croatia": 3, "dubrovnik": 3,
    "france": 3, "provence": 3,
    "germany": 3,
    "vienna": 3, "venice": 3, "valletta": 3, "nicosia": 3, "bruges": 3,
    "japan": 3, "tokyo": 3, "kyoto": 3,
    "south korea": 3, "seoul": 3,
    "singapore": 3,
    "central america": 3, "costa rica": 3,
    "mediterranean": 3, "caribbean": 3,
    "rio de janeiro": 3, "santiago": 3,
    "scottish highlands": 3, "edinburgh": 3,
    "cotswolds": 3, "dublin": 3,
    "tel aviv": 3, "beirut": 3,
    "auckland": 3, "queenstown": 3,
    "new zealand": 3, "australia": 3, "sydney": 3, "melbourne": 3,
    "patagonia": 3,
    "algarve": 3, "azores": 3,
    "orlando": 3, "new york": 4,                 # NY bumps to tier 4

    # ---- Tier 4: expensive ----
    "iceland": 4, "reykjavik": 4,
    "norway": 4, "denmark": 4, "copenhagen": 4,
    "scandinavia": 4,
    "faroe islands": 4,
    "switzerland": 4, "zurich": 4,
    "alps": 4, "dolomites": 4,
    "london": 4, "paris": 4, "amsterdam": 4,
    "dubai": 4, "doha": 4, "muscat": 4,

    # ---- Tier 5: ultra-luxury ----
    "maldives": 5, "bora bora": 5,
    "monaco": 5,
    "pacific islands": 5,
}


# ---------------------------------------------------------------------------
# 3.  MIN_DAILY_BUDGET_USD per cost tier
# ---------------------------------------------------------------------------
# Per-person-per-day USD floor. Below this -> budget_too_low fires.

MIN_DAILY_BUDGET_USD: Dict[int, float] = {
    1: 25.0,    # backpacker cheap
    2: 50.0,    # budget-friendly
    3: 100.0,   # mid-range
    4: 200.0,   # expensive
    5: 400.0,   # ultra-luxury (Maldives, Bora Bora)
}

DEFAULT_COST_TIER: int = 3   # neutral fallback for unknown destinations


def get_cost_tier(name: str) -> int:
    """Cost tier 1-5; returns DEFAULT_COST_TIER for unknown destinations."""
    return COST_TIER.get(normalize_location(name), DEFAULT_COST_TIER)


def get_min_daily_budget_usd(name: str) -> float:
    """Per-person-per-day USD floor for the given destination."""
    return MIN_DAILY_BUDGET_USD[get_cost_tier(name)]


# ---------------------------------------------------------------------------
# 4.  MIN_DAYS  (recommended minimum stay to make the trip worthwhile)
# ---------------------------------------------------------------------------

# Default minimum: 2 days for any destination not listed.
DEFAULT_MIN_DAYS: int = 2

MIN_DAYS: Dict[str, int] = {
    # Big regions / countries that demand longer stays
    "new zealand":          7,
    "patagonia":            7,
    "iceland":              5,
    "japan":                7,
    "thailand":             5,
    "vietnam":              7,
    "morocco":              5,
    "india":                7,
    "italy":                5,
    "greece":               5,
    "south africa":         7,
    "peru":                 5,
    "indonesia":            5,
    "australia":            7,
    "argentina":            7,
    "egypt":                4,
    "turkey":               5,
    "nepal":                7,
    "sri lanka":            5,
    "mexico":               4,
    "spain":                5,
    "portugal":             4,
    "france":               4,
    "switzerland":          4,
    "kenya":                5,
    "cambodia":             4,
    "laos":                 4,
    "malaysia":             4,
    "colombia":             5,
    "georgia":              4,
    "jordan":               4,
    "scandinavia":          7,
    "faroe islands":        4,
    "azores":               4,
    "scottish highlands":   4,
    "cotswolds":            3,
    "tuscany":              4,
    "amalfi coast":         3,
    "alps":                 5,
    "dolomites":            4,
    "cappadocia":           3,
    "balkans":              5,
    "eastern europe":       5,
    "southeast asia":       10,
    "central america":      7,
    "sub-saharan africa":   7,
    "mediterranean":        7,
    "caribbean":            5,
    "pacific islands":      5,
    "caucasus":             5,
    "algarve":              4,
    # Destination-resort islands typically take a week
    "maldives":             5,
    "bora bora":            5,
    "bali":                 4,
}


def get_min_days(name: str) -> int:
    """Recommended minimum stay (days). Falls back to DEFAULT_MIN_DAYS."""
    return MIN_DAYS.get(normalize_location(name), DEFAULT_MIN_DAYS)


# ---------------------------------------------------------------------------
# 5.  SEASONAL AVAILABILITY  (best months / avoid months)
# ---------------------------------------------------------------------------
# Months are integer sets, 1=Jan ... 12=Dec.
# - BEST_MONTHS: ideal travel window (best weather / least crowded)
# - AVOID_MONTHS: actively bad (monsoon, hurricane, polar dark, extreme heat)
# Unknown destinations default to "no preference" (any month is fine).

ALL_MONTHS: FrozenSet[int] = frozenset(range(1, 13))

BEST_MONTHS: Dict[str, FrozenSet[int]] = {
    # Mediterranean / Southern Europe — late spring + early autumn
    "italy":         frozenset({4, 5, 6, 9, 10}),
    "rome":          frozenset({4, 5, 6, 9, 10}),
    "florence":      frozenset({4, 5, 6, 9, 10}),
    "milan":         frozenset({4, 5, 6, 9, 10}),
    "venice":        frozenset({4, 5, 6, 9, 10}),
    "tuscany":       frozenset({4, 5, 6, 9, 10}),
    "amalfi coast":  frozenset({5, 6, 9, 10}),
    "spain":         frozenset({4, 5, 6, 9, 10}),
    "barcelona":     frozenset({4, 5, 6, 9, 10}),
    "seville":       frozenset({3, 4, 5, 10, 11}),
    "greece":        frozenset({5, 6, 9, 10}),
    "athens":        frozenset({4, 5, 6, 9, 10}),
    "santorini":     frozenset({5, 6, 9, 10}),
    "portugal":      frozenset({4, 5, 6, 9, 10}),
    "lisbon":        frozenset({4, 5, 6, 9, 10}),
    "porto":         frozenset({4, 5, 6, 9, 10}),
    "algarve":       frozenset({5, 6, 7, 8, 9}),
    "azores":        frozenset({5, 6, 7, 8, 9}),
    "croatia":       frozenset({5, 6, 9, 10}),
    "dubrovnik":     frozenset({5, 6, 9, 10}),
    "split":         frozenset({5, 6, 9, 10}),
    "kotor":         frozenset({5, 6, 9, 10}),
    "balkans":       frozenset({5, 6, 9, 10}),
    "mediterranean": frozenset({5, 6, 9, 10}),

    # Western Europe
    "france":     frozenset({4, 5, 6, 9, 10}),
    "paris":      frozenset({4, 5, 6, 9, 10}),
    "provence":   frozenset({5, 6, 9, 10}),
    "london":     frozenset({5, 6, 7, 8, 9}),
    "amsterdam":  frozenset({4, 5, 6, 7, 8, 9}),
    "edinburgh":  frozenset({5, 6, 7, 8, 9}),
    "scottish highlands": frozenset({5, 6, 7, 8, 9}),
    "dublin":     frozenset({5, 6, 7, 8, 9}),
    "cotswolds":  frozenset({5, 6, 7, 8, 9}),

    # Central / Eastern Europe
    "prague":          frozenset({4, 5, 6, 7, 8, 9}),
    "vienna":          frozenset({4, 5, 6, 9, 10}),
    "budapest":        frozenset({4, 5, 6, 9, 10}),
    "tallinn":         frozenset({5, 6, 7, 8, 9}),
    "riga":            frozenset({5, 6, 7, 8, 9}),
    "ljubljana":       frozenset({4, 5, 6, 9, 10}),
    "eastern europe":  frozenset({5, 6, 7, 8, 9}),

    # Cold / Nordic — short summer windows
    "iceland":       frozenset({6, 7, 8}),
    "reykjavik":     frozenset({6, 7, 8}),
    "scandinavia":   frozenset({6, 7, 8}),
    "copenhagen":    frozenset({5, 6, 7, 8}),
    "faroe islands": frozenset({6, 7, 8}),

    # Alpine — split: hiking summer / skiing winter
    "alps":          frozenset({1, 2, 3, 6, 7, 8, 9, 12}),
    "dolomites":     frozenset({1, 2, 3, 6, 7, 8, 9, 12}),
    "switzerland":   frozenset({1, 2, 6, 7, 8, 9, 12}),
    "zurich":        frozenset({4, 5, 6, 7, 8, 9}),
    "queenstown":    frozenset({1, 2, 6, 7, 8, 12}),

    # Middle East — avoid summer extreme heat
    "dubai":     frozenset({11, 12, 1, 2, 3}),
    "doha":      frozenset({11, 12, 1, 2, 3}),
    "muscat":    frozenset({11, 12, 1, 2, 3}),
    "egypt":     frozenset({10, 11, 12, 1, 2, 3, 4}),
    "cairo":     frozenset({10, 11, 12, 1, 2, 3, 4}),
    "morocco":   frozenset({3, 4, 5, 9, 10, 11}),
    "marrakech": frozenset({3, 4, 5, 9, 10, 11}),
    "tangier":   frozenset({4, 5, 6, 9, 10}),
    "jordan":    frozenset({3, 4, 5, 10, 11}),
    "petra":     frozenset({3, 4, 5, 10, 11}),
    "istanbul":  frozenset({4, 5, 6, 9, 10}),
    "cappadocia":frozenset({4, 5, 6, 9, 10}),
    "tel aviv":  frozenset({3, 4, 5, 10, 11}),
    "beirut":    frozenset({4, 5, 6, 9, 10}),
    "turkey":    frozenset({4, 5, 6, 9, 10}),

    # South / Southeast Asia — avoid monsoon
    "thailand":   frozenset({11, 12, 1, 2, 3}),
    "bangkok":    frozenset({11, 12, 1, 2}),
    "vietnam":    frozenset({11, 12, 1, 2, 3, 4}),
    "hanoi":      frozenset({10, 11, 12, 1, 2, 3, 4}),
    "ho chi minh city": frozenset({12, 1, 2, 3}),
    "cambodia":   frozenset({11, 12, 1, 2, 3}),
    "siem reap":  frozenset({11, 12, 1, 2, 3}),
    "laos":       frozenset({11, 12, 1, 2}),
    "luang prabang": frozenset({11, 12, 1, 2}),
    "indonesia":  frozenset({5, 6, 7, 8, 9}),
    "bali":       frozenset({4, 5, 6, 7, 8, 9}),
    "singapore":  frozenset({2, 3, 4, 7, 8}),
    "malaysia":   frozenset({3, 4, 5, 6, 7, 8}),
    "kuala lumpur": frozenset({5, 6, 7, 8}),
    "india":      frozenset({10, 11, 12, 1, 2, 3}),
    "mumbai":     frozenset({11, 12, 1, 2}),
    "jaipur":     frozenset({10, 11, 12, 1, 2, 3}),
    "sri lanka":  frozenset({12, 1, 2, 3}),
    "colombo":    frozenset({1, 2, 3}),
    "nepal":      frozenset({3, 4, 5, 10, 11}),
    "kathmandu":  frozenset({3, 4, 10, 11}),
    "southeast asia": frozenset({11, 12, 1, 2, 3}),

    # East Asia
    "japan":  frozenset({3, 4, 5, 10, 11}),         # cherry blossom + autumn leaves
    "tokyo":  frozenset({3, 4, 5, 10, 11}),
    "kyoto":  frozenset({3, 4, 5, 10, 11}),
    "seoul":  frozenset({4, 5, 9, 10}),

    # Africa
    "kenya":              frozenset({1, 2, 6, 7, 8, 9, 10}),
    "nairobi":            frozenset({1, 2, 6, 7, 8, 9, 10}),
    "south africa":       frozenset({3, 4, 5, 9, 10, 11}),
    "cape town":          frozenset({2, 3, 4, 11, 12}),
    "sub-saharan africa": frozenset({6, 7, 8, 9}),

    # Americas
    "mexico":         frozenset({11, 12, 1, 2, 3, 4}),
    "mexico city":    frozenset({3, 4, 5, 10, 11}),
    "cancun":         frozenset({11, 12, 1, 2, 3, 4}),
    "cuba": frozenset({11, 12, 1, 2, 3}),  "havana": frozenset({11, 12, 1, 2, 3}),
    "colombia":       frozenset({12, 1, 2, 3, 7, 8}),
    "bogota":         frozenset({12, 1, 2, 3}),
    "bogotá":         frozenset({12, 1, 2, 3}),
    "medellin":       frozenset({12, 1, 2, 3, 7, 8}),
    "medellín":       frozenset({12, 1, 2, 3, 7, 8}),
    "cartagena":      frozenset({12, 1, 2, 3}),
    "peru":           frozenset({5, 6, 7, 8, 9}),
    "lima":           frozenset({12, 1, 2, 3, 4}),
    "cusco":          frozenset({5, 6, 7, 8, 9}),
    "argentina":      frozenset({3, 4, 10, 11}),
    "buenos aires":   frozenset({3, 4, 10, 11}),
    "patagonia":      frozenset({11, 12, 1, 2, 3}),
    "chile":          frozenset({11, 12, 1, 2, 3}),
    "santiago":       frozenset({3, 4, 10, 11}),
    "rio de janeiro": frozenset({4, 5, 9, 10}),
    "central america":frozenset({12, 1, 2, 3, 4}),
    "caribbean":      frozenset({12, 1, 2, 3, 4}),
    "costa rica":     frozenset({12, 1, 2, 3, 4}),
    "new york":       frozenset({4, 5, 9, 10}),
    "orlando":        frozenset({3, 4, 10, 11}),

    # Tropical luxury islands
    "maldives":        frozenset({11, 12, 1, 2, 3, 4}),
    "bora bora":       frozenset({5, 6, 7, 8, 9, 10}),
    "pacific islands": frozenset({5, 6, 7, 8, 9, 10}),

    # Oceania
    "australia":   frozenset({3, 4, 5, 9, 10, 11}),
    "sydney":      frozenset({3, 4, 9, 10, 11}),
    "melbourne":   frozenset({3, 4, 10, 11}),
    "new zealand": frozenset({1, 2, 11, 12}),
    "auckland":    frozenset({1, 2, 11, 12}),
}

# Months that are actively bad (monsoon / hurricane / extreme heat / closed)
AVOID_MONTHS: Dict[str, FrozenSet[int]] = {
    # Heavy rainy season / monsoon
    "thailand":         frozenset({8, 9, 10}),
    "bali":             frozenset({1, 2, 12}),
    "vietnam":          frozenset({7, 8, 9}),
    "cambodia":         frozenset({7, 8, 9}),
    "india":            frozenset({6, 7, 8, 9}),
    "mumbai":           frozenset({6, 7, 8, 9}),
    "sri lanka":        frozenset({5, 6, 7, 8, 10, 11}),
    "nepal":            frozenset({6, 7, 8}),
    "kathmandu":        frozenset({6, 7, 8}),
    "southeast asia":   frozenset({7, 8, 9}),
    # Caribbean / Atlantic hurricane peak
    "caribbean":        frozenset({8, 9, 10}),
    "cancun":           frozenset({9, 10}),
    "central america":  frozenset({9, 10}),
    "costa rica":       frozenset({9, 10}),
    # Middle East summer
    "dubai":            frozenset({6, 7, 8}),
    "doha":             frozenset({6, 7, 8}),
    "muscat":           frozenset({6, 7, 8}),
    "egypt":            frozenset({6, 7, 8}),
    "cairo":            frozenset({6, 7, 8}),
    # Polar dark winter
    "iceland":          frozenset({11, 12, 1}),
    "reykjavik":        frozenset({11, 12, 1}),
    "faroe islands":    frozenset({11, 12, 1}),
    # Andean rainy season
    "peru":             frozenset({1, 2, 3}),
    "cusco":            frozenset({1, 2, 3}),
}

# Map seasons -> integer month sets (Northern Hemisphere convention)
SEASON_TO_MONTHS: Dict[str, FrozenSet[int]] = {
    "spring":  frozenset({3, 4, 5}),
    "summer":  frozenset({6, 7, 8}),
    "autumn":  frozenset({9, 10, 11}),
    "fall":    frozenset({9, 10, 11}),
    "winter":  frozenset({12, 1, 2}),
}

# Map month name -> integer
MONTH_NAME_TO_INT: Dict[str, int] = {
    "january":   1, "jan": 1,
    "february":  2, "feb": 2,
    "march":     3, "mar": 3,
    "april":     4, "apr": 4,
    "may":       5,
    "june":      6, "jun": 6,
    "july":      7, "jul": 7,
    "august":    8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october":  10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def date_token_to_months(token: str) -> Set[int]:
    """
    Resolve a NER DATE span (e.g. "July", "in spring", "next month") into
    the set of integer months it covers.

    Returns the empty set if the span cannot be resolved.  Caller treats
    an empty set as "no temporal constraint" (no season match check fired).
    """
    if not token:
        return set()
    t = token.lower().strip()
    # strip filler words
    for prefix in ("in the ", "in ", "during the ", "during ", "this ",
                   "next ", "over the ", "over "):
        if t.startswith(prefix):
            t = t[len(prefix):]
            break

    # Direct month match
    if t in MONTH_NAME_TO_INT:
        return {MONTH_NAME_TO_INT[t]}
    # Season match
    if t in SEASON_TO_MONTHS:
        return set(SEASON_TO_MONTHS[t])
    # Multi-word containing season
    for season, months in SEASON_TO_MONTHS.items():
        if season in t:
            return set(months)
    # Multi-word containing month
    for name, m_id in MONTH_NAME_TO_INT.items():
        if name in t.split():
            return {m_id}
    return set()


def is_season_match(name: str, requested_months: Set[int]) -> Optional[bool]:
    """
    Check whether the requested travel time matches the destination's
    recommended season window.

    Returns
    -------
    True   - intersect with BEST_MONTHS or no AVOID_MONTHS overlap.
    False  - lies entirely inside AVOID_MONTHS, or zero overlap with
             BEST_MONTHS when those are defined.
    None   - destination unknown / no temporal request -> no constraint.
    """
    canonical = normalize_location(name)
    if not canonical or not requested_months:
        return None

    avoid = AVOID_MONTHS.get(canonical, frozenset())
    if avoid and requested_months.issubset(avoid):
        return False

    best = BEST_MONTHS.get(canonical)
    if best is None:
        return None
    return bool(requested_months & best)


# ---------------------------------------------------------------------------
# 6.  AVAILABLE_ACTIVITIES (whitelist per destination)
# ---------------------------------------------------------------------------
# Aligned with core/schema.py ACTIVITIES.
#
# Activities universally OK in any city/destination — never fire
# activity_mismatch on these.
UNIVERSAL_ACTIVITIES: FrozenSet[str] = frozenset({
    "sightseeing", "photography", "shopping",
    "local markets", "art galleries", "museums",
    "food tours", "cooking classes", "festivals", "concerts",
    "street food",
})

# Per-destination activity whitelists.  Universal activities are added
# automatically.  An activity not in the whitelist (and not universal)
# triggers activity_mismatch.
_RAW_ACTIVITY_MAP: Dict[str, Set[str]] = {
    # Beach / island
    "bali":          {"beaches", "snorkeling", "diving", "surfing", "spa", "yoga", "boat tours", "temples"},
    "maldives":      {"beaches", "snorkeling", "diving", "spa", "boat tours"},
    "bora bora":     {"beaches", "snorkeling", "diving", "spa", "boat tours"},
    "pacific islands": {"beaches", "snorkeling", "diving", "boat tours", "surfing"},
    "santorini":     {"beaches", "wine tasting", "boat tours", "snorkeling", "spa"},
    "cancun":        {"beaches", "snorkeling", "diving", "boat tours", "nightlife", "surfing"},
    "algarve":       {"beaches", "surfing", "boat tours", "wine tasting"},
    "azores":        {"hiking", "whale watching", "boat tours", "spa", "hot springs"},
    "amalfi coast":  {"beaches", "boat tours", "wine tasting", "vineyard tours"},
    "caribbean":     {"beaches", "snorkeling", "diving", "boat tours", "surfing", "nightlife"},
    "colombo":       {"beaches", "snorkeling", "boat tours", "temples"},
    "cartagena":     {"beaches", "boat tours", "nightlife"},
    "rio de janeiro":{"beaches", "nightlife", "festivals", "hiking"},
    "havana":        {"nightlife", "concerts", "beaches"},
    "tel aviv":      {"beaches", "nightlife", "diving"},
    "beirut":        {"nightlife", "beaches"},

    # Big cosmopolitan cities (full nightlife, museums, tours)
    "paris":         {"museums", "art galleries", "wine tasting", "vineyard tours", "nightlife"},
    "london":        {"museums", "art galleries", "nightlife", "concerts"},
    "amsterdam":     {"museums", "art galleries", "nightlife", "cycling", "concerts"},
    "rome":          {"museums", "art galleries", "archaeological sites", "wine tasting", "vineyard tours"},
    "florence":      {"museums", "art galleries", "wine tasting", "vineyard tours"},
    "venice":        {"museums", "art galleries", "boat tours"},
    "milan":         {"art galleries", "nightlife", "wine tasting"},
    "barcelona":     {"museums", "art galleries", "beaches", "nightlife", "concerts"},
    "vienna":        {"museums", "art galleries", "concerts"},
    "prague":        {"museums", "art galleries", "nightlife", "concerts"},
    "budapest":      {"museums", "art galleries", "spa", "hot springs", "nightlife"},
    "lisbon":        {"museums", "art galleries", "nightlife", "wine tasting", "surfing"},
    "porto":         {"wine tasting", "vineyard tours", "art galleries"},
    "athens":        {"museums", "archaeological sites", "art galleries"},
    "edinburgh":     {"museums", "art galleries", "concerts", "festivals"},
    "dublin":        {"museums", "art galleries", "nightlife", "concerts"},
    "berlin":        {"museums", "art galleries", "nightlife", "concerts"},
    "copenhagen":    {"museums", "art galleries", "cycling"},
    "tokyo":         {"museums", "temples", "nightlife", "art galleries"},
    "kyoto":         {"temples", "monastery visits", "museums", "art galleries"},
    "seoul":         {"museums", "art galleries", "nightlife", "spa", "concerts"},
    "bangkok":       {"temples", "nightlife", "spa"},
    "singapore":     {"museums", "art galleries", "nightlife"},
    "kuala lumpur":  {"museums", "nightlife", "shopping"},
    "new york":      {"museums", "art galleries", "nightlife", "concerts"},
    "mexico city":   {"museums", "art galleries", "archaeological sites", "nightlife"},
    "buenos aires":  {"museums", "art galleries", "nightlife", "wine tasting", "concerts"},
    "dubai":         {"shopping", "spa", "camel riding"},
    "doha":          {"museums", "shopping"},
    "muscat":        {"museums", "spa", "diving"},
    "marrakech":     {"local markets", "spa", "camel riding", "monastery visits"},
    "istanbul":      {"museums", "temples", "art galleries", "nightlife"},
    "cairo":         {"museums", "archaeological sites", "camel riding"},
    "petra":         {"archaeological sites", "camel riding", "hiking"},
    "jaipur":        {"temples", "monastery visits", "museums", "shopping"},
    "mumbai":        {"art galleries", "nightlife"},
    "siem reap":     {"temples", "archaeological sites", "monastery visits"},
    "luang prabang": {"temples", "monastery visits"},
    "kathmandu":     {"temples", "monastery visits", "hiking"},
    "tbilisi":       {"wine tasting", "vineyard tours", "monastery visits"},
    "tangier":       {"local markets"},
    "valletta":      {"museums", "diving", "boat tours"},
    "split":         {"beaches", "boat tours", "diving"},
    "dubrovnik":     {"boat tours", "kayaking", "diving"},
    "kotor":         {"boat tours", "kayaking", "hiking"},
    "tallinn":       {"museums"},
    "riga":          {"museums"},
    "ljubljana":     {"hiking", "kayaking"},
    "nicosia":       {"museums", "archaeological sites"},
    "bruges":        {"museums", "boat tours"},
    "seville":       {"art galleries", "wine tasting", "concerts"},
    "monaco":        {"nightlife", "wine tasting", "boat tours"},
    "orlando":       {"sightseeing", "shopping"},
    "ho chi minh city": {"museums", "nightlife"},
    "hanoi":         {"museums", "temples"},
    "lima":          {"museums", "art galleries", "surfing"},
    "cusco":         {"archaeological sites", "hiking", "monastery visits"},
    "la paz":        {"hiking", "archaeological sites"},
    "santiago":      {"wine tasting", "vineyard tours", "museums"},
    "bogota":        {"museums", "art galleries", "nightlife"},
    "bogotá":        {"museums", "art galleries", "nightlife"},
    "medellin":      {"nightlife", "art galleries"},
    "medellín":      {"nightlife", "art galleries"},

    # Nature / hiking / adventure
    "iceland":       {"hiking", "hot springs", "whale watching", "bird watching", "spa"},
    "reykjavik":     {"hot springs", "whale watching", "spa"},
    "patagonia":     {"hiking", "camping", "kayaking", "rock climbing", "bird watching"},
    "new zealand":   {"hiking", "kayaking", "rock climbing", "skiing", "bungee jumping", "zip-lining", "surfing", "camping"},
    "auckland":      {"surfing", "boat tours", "hiking"},
    "queenstown":    {"skiing", "hiking", "bungee jumping", "rock climbing", "zip-lining"},
    "alps":          {"skiing", "hiking", "rock climbing", "paragliding", "camping"},
    "dolomites":     {"skiing", "hiking", "rock climbing", "paragliding", "camping"},
    "switzerland":   {"skiing", "hiking", "rock climbing"},
    "zurich":        {"museums", "art galleries", "hiking"},
    "scottish highlands": {"hiking", "camping", "whale watching", "bird watching"},
    "cotswolds":     {"hiking", "cycling"},
    "scandinavia":   {"hiking", "skiing", "spa", "hot springs"},
    "faroe islands": {"hiking", "bird watching", "boat tours"},
    "tuscany":       {"wine tasting", "vineyard tours", "cycling", "cooking classes"},
    "provence":      {"wine tasting", "vineyard tours", "cycling", "cooking classes"},
    "cappadocia":    {"paragliding", "hiking", "monastery visits", "archaeological sites"},
    "nepal":         {"hiking", "rock climbing", "monastery visits", "camping"},
    "peru":          {"hiking", "archaeological sites", "monastery visits"},
    "argentina":     {"hiking", "wine tasting", "vineyard tours"},
    "kenya":         {"safaris", "bird watching", "camping", "horse riding"},
    "nairobi":       {"safaris"},
    "south africa":  {"safaris", "wine tasting", "vineyard tours", "diving", "hiking", "surfing"},
    "cape town":     {"wine tasting", "vineyard tours", "diving", "hiking", "beaches", "surfing"},
    "sub-saharan africa": {"safaris", "bird watching", "horse riding", "camping"},
    "morocco":       {"camel riding", "hiking", "local markets", "spa"},
    "australia":     {"surfing", "diving", "hiking", "snorkeling", "bird watching"},
    "sydney":        {"beaches", "surfing", "diving", "art galleries", "nightlife"},
    "melbourne":     {"art galleries", "wine tasting", "concerts"},
    "costa rica":    {"hiking", "kayaking", "surfing", "zip-lining", "bird watching"},
    "central america":{"hiking", "diving", "snorkeling", "surfing", "archaeological sites"},
    "balkans":       {"hiking", "boat tours", "wine tasting", "monastery visits"},
    "eastern europe":{"museums", "art galleries", "spa", "hot springs", "concerts"},
    "mediterranean": {"beaches", "boat tours", "snorkeling", "diving", "wine tasting"},
    "caucasus":      {"hiking", "wine tasting", "monastery visits"},

    # Country-level fallbacks
    "italy":      {"museums", "art galleries", "wine tasting", "vineyard tours", "archaeological sites", "beaches"},
    "france":     {"museums", "art galleries", "wine tasting", "vineyard tours", "skiing", "beaches"},
    "spain":      {"beaches", "museums", "art galleries", "nightlife", "wine tasting"},
    "portugal":   {"beaches", "wine tasting", "vineyard tours", "surfing"},
    "greece":     {"beaches", "archaeological sites", "boat tours", "museums"},
    "japan":      {"temples", "museums", "art galleries", "skiing", "monastery visits"},
    "thailand":   {"beaches", "temples", "diving", "snorkeling", "spa", "yoga", "nightlife"},
    "vietnam":    {"beaches", "kayaking", "hiking", "temples"},
    "cambodia":   {"temples", "archaeological sites", "monastery visits"},
    "laos":       {"temples", "monastery visits", "kayaking", "hiking"},
    "indonesia":  {"beaches", "snorkeling", "diving", "surfing", "temples"},
    "malaysia":   {"beaches", "diving", "hiking", "temples"},
    "india":      {"temples", "monastery visits", "yoga", "spa"},
    "sri lanka":  {"beaches", "safaris", "temples", "yoga", "surfing"},
    "egypt":      {"archaeological sites", "camel riding", "diving", "snorkeling"},
    "turkey":     {"museums", "archaeological sites", "spa", "paragliding"},
    "jordan":     {"archaeological sites", "camel riding", "hiking", "diving"},
    "georgia":    {"wine tasting", "vineyard tours", "monastery visits", "hiking"},
    "mexico":     {"beaches", "snorkeling", "archaeological sites", "spa"},
    "cuba":       {"beaches", "concerts", "nightlife"},
    "colombia":   {"beaches", "hiking", "art galleries", "nightlife"},
    "croatia":    {"beaches", "boat tours", "kayaking", "diving"},
    "switzerland":{"skiing", "hiking", "wine tasting"},
    "ireland":    {"hiking", "concerts"},
}

AVAILABLE_ACTIVITIES: Dict[str, FrozenSet[str]] = {
    loc: frozenset(activities | UNIVERSAL_ACTIVITIES)
    for loc, activities in _RAW_ACTIVITY_MAP.items()
}


def is_activity_match(name: str, activity: str) -> Optional[bool]:
    """
    Returns True/False whether the activity is reasonable at the destination.

    Returns None when the destination is not in the knowledge base — caller
    treats unknown destinations as "no constraint" so we don't punish users
    for valid but unlisted places.
    """
    if not activity:
        return None
    canonical = normalize_location(name)
    activity = activity.lower().strip()

    # Universal activities work anywhere
    if activity in UNIVERSAL_ACTIVITIES:
        return True

    avail = AVAILABLE_ACTIVITIES.get(canonical)
    if avail is None:
        return None
    return activity in avail


# ---------------------------------------------------------------------------
# 7.  TRAVEL_TYPE_MAX_GROUP  (group-size cap by travel category)
# ---------------------------------------------------------------------------

DEFAULT_MAX_GROUP: int = 12

TRAVEL_TYPE_MAX_GROUP: Dict[str, int] = {
    "honeymoon":       2,
    "romantic":        2,
    "solo travel":     1,

    "business":        4,
    "wellness":        4,
    "spiritual":       6,
    "photography":     6,

    "adventure":       8,
    "backpacking":     8,
    "hiking":          8,
    "luxury":          8,
    "eco":             8,
    "nature":          8,

    "family":         10,
    "cultural":       12,
    "historical":     12,
    "educational":    20,
    "volunteer":      20,
    "cruise":         30,

    "beach":          12,
    "food":           10,
    "shopping":       10,
    "nightlife":      12,
    "road trip":       6,
    "budget-friendly": 12,
}


def get_max_group_size(travel_type: Optional[str]) -> int:
    """Maximum sensible group size for a travel type."""
    if not travel_type:
        return DEFAULT_MAX_GROUP
    return TRAVEL_TYPE_MAX_GROUP.get(travel_type.lower().strip(), DEFAULT_MAX_GROUP)


# ---------------------------------------------------------------------------
# 8.  CURRENCY_TO_USD  (static FX rates for budget normalization)
# ---------------------------------------------------------------------------
# Approximate mid-2025 rates - good enough for feasibility checks.

CURRENCY_TO_USD: Dict[str, float] = {
    "usd": 1.00, "us dollar": 1.00, "us dollars": 1.00, "$": 1.00,
    "dollar": 1.00, "dollars": 1.00, "buck": 1.00, "bucks": 1.00,
    "eur": 1.08, "euro": 1.08, "euros": 1.08, "€": 1.08,
    "gbp": 1.27, "pound": 1.27, "pounds": 1.27, "sterling": 1.27, "£": 1.27,
    "jpy": 0.0067, "yen": 0.0067, "¥": 0.0067,
    "cny": 0.14,  "yuan": 0.14, "rmb": 0.14,
    "inr": 0.012, "rupee": 0.012, "rupees": 0.012,
    "aud": 0.66,  "australian dollar": 0.66,  "australian dollars": 0.66,
    "cad": 0.74,  "canadian dollar": 0.74,    "canadian dollars": 0.74,
    "nzd": 0.61,  "new zealand dollar": 0.61, "new zealand dollars": 0.61,
    "chf": 1.13,  "swiss franc": 1.13,        "swiss francs": 1.13,
    "aed": 0.27,  "dirham": 0.27,             "dirhams": 0.27,
    "sar": 0.27,  "riyal": 0.27,              "riyals": 0.27,
    "qar": 0.27,  "qatari riyal": 0.27,
    "thb": 0.028, "baht": 0.028,
    "myr": 0.21,  "ringgit": 0.21,
    "sgd": 0.74,  "singapore dollar": 0.74,
    "hkd": 0.13,  "hong kong dollar": 0.13,
    "krw": 0.00073, "won": 0.00073,
    "vnd": 0.000041, "dong": 0.000041,
    "idr": 0.000064, "rupiah": 0.000064,
    "egp": 0.020, "egyptian pound": 0.020,
    "mad": 0.10,  "dirham morocco": 0.10,
    "mxn": 0.054, "peso": 0.054, "pesos": 0.054,
    "brl": 0.18,  "real": 0.18, "reais": 0.18,
    "ars": 0.0011, "argentine peso": 0.0011,
    "zar": 0.054, "rand": 0.054,
    "try": 0.030, "lira": 0.030,
}

# Vague-budget phrasings -> nominal USD value (used by feature extractor when
# the NER span is "tight budget", "shoestring", "unlimited", etc.)
VAGUE_BUDGET_USD: Dict[str, float] = {
    "shoestring":    300.0,
    "tight":         500.0,
    "low":           700.0,
    "budget":        800.0,
    "moderate":     1500.0,
    "medium":       1500.0,
    "flexible":     3000.0,
    "generous":     5000.0,
    "unlimited":   15000.0,
}


def to_usd(amount: float, currency: str) -> Optional[float]:
    """
    Convert ``amount`` from ``currency`` to USD using static rates.
    Returns ``None`` if the currency token is unknown.
    """
    if amount is None or currency is None:
        return None
    rate = CURRENCY_TO_USD.get(str(currency).lower().strip())
    if rate is None:
        return None
    return float(amount) * rate


# ---------------------------------------------------------------------------
# 9.  DATE-OUT-OF-RANGE thresholds
# ---------------------------------------------------------------------------

# A date is "actionable" if it is at least N days from now and at most M days.
DATE_MIN_DAYS_AHEAD: int = 3
DATE_MAX_DAYS_AHEAD: int = 730  # 2 years


# ---------------------------------------------------------------------------
# 10.  PUBLIC API
# ---------------------------------------------------------------------------

__all__ = [
    # Data
    "LOCATION_TYPE", "LOCATION_TYPE_ID",
    "COST_TIER", "DEFAULT_COST_TIER",
    "MIN_DAILY_BUDGET_USD",
    "MIN_DAYS", "DEFAULT_MIN_DAYS",
    "BEST_MONTHS", "AVOID_MONTHS",
    "SEASON_TO_MONTHS", "MONTH_NAME_TO_INT",
    "AVAILABLE_ACTIVITIES", "UNIVERSAL_ACTIVITIES",
    "TRAVEL_TYPE_MAX_GROUP", "DEFAULT_MAX_GROUP",
    "CURRENCY_TO_USD", "VAGUE_BUDGET_USD",
    "DATE_MIN_DAYS_AHEAD", "DATE_MAX_DAYS_AHEAD",
    # Helpers
    "normalize_location",
    "get_location_type", "get_location_type_id", "is_known_location",
    "get_cost_tier", "get_min_daily_budget_usd",
    "get_min_days",
    "date_token_to_months", "is_season_match",
    "is_activity_match",
    "get_max_group_size",
    "to_usd",
]


# ---------------------------------------------------------------------------
# 11.  SELF-TEST  (run with `python -m feasibility_model.core.knowledge_base`)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """Quick smoke test of every helper.  Raises AssertionError on failure."""
    print("[KB self-test] starting ...")

    # normalize_location
    assert normalize_location("the Maldives") == "maldives"
    assert normalize_location("  New York  ") == "new york"
    assert normalize_location(None) == ""

    # location_type
    assert get_location_type("Paris") == "city"
    assert get_location_type("Italy") == "country"
    assert get_location_type("the Maldives") == "region"
    assert get_location_type("Atlantis") is None
    assert get_location_type_id("Paris") == 0
    assert get_location_type_id("Italy") == 1
    assert get_location_type_id("Atlantis") == -1

    # cost tier + daily budget
    assert get_cost_tier("Maldives") == 5
    assert get_cost_tier("Vietnam") == 1
    assert get_cost_tier("Atlantis") == DEFAULT_COST_TIER
    assert get_min_daily_budget_usd("Maldives") == 400.0
    assert get_min_daily_budget_usd("Vietnam") == 25.0

    # min days
    assert get_min_days("New Zealand") == 7
    assert get_min_days("Paris") == DEFAULT_MIN_DAYS

    # date token resolution
    assert date_token_to_months("July") == {7}
    assert date_token_to_months("in July") == {7}
    assert date_token_to_months("spring") == {3, 4, 5}
    assert date_token_to_months("this summer") == {6, 7, 8}
    assert date_token_to_months("during Christmas") == set()  # no fallback
    assert date_token_to_months("over the holidays") == set()
    assert date_token_to_months("") == set()

    # season match
    assert is_season_match("Bali", {7, 8}) is True
    assert is_season_match("Bali", {1, 2}) is False     # in AVOID_MONTHS
    assert is_season_match("Iceland", {6, 7}) is True
    assert is_season_match("Iceland", {12, 1}) is False
    assert is_season_match("Atlantis", {6, 7}) is None  # unknown
    assert is_season_match("Bali", set()) is None       # no temporal req

    # activity match
    assert is_activity_match("Bali", "snorkeling") is True
    assert is_activity_match("Bali", "skiing") is False
    assert is_activity_match("Prague", "museums") is True
    assert is_activity_match("Prague", "diving") is False
    assert is_activity_match("Atlantis", "skiing") is None
    # universal activity at any known dest
    assert is_activity_match("Prague", "sightseeing") is True

    # group size
    assert get_max_group_size("honeymoon") == 2
    assert get_max_group_size("solo travel") == 1
    assert get_max_group_size("cruise") == 30
    assert get_max_group_size(None) == DEFAULT_MAX_GROUP
    assert get_max_group_size("unknownXYZ") == DEFAULT_MAX_GROUP

    # currency
    assert to_usd(1000, "EUR") == 1080.0
    assert to_usd(1000, "euros") == 1080.0
    assert to_usd(500, "$") == 500.0
    assert to_usd(5000, "dirhams") == 1350.0
    assert to_usd(100, "klingon-credits") is None

    # NER vocabulary coverage check (sanity - print only)
    try:
        from core.schema import LOCATIONS  # may fail if run standalone
        all_locs = (
            LOCATIONS["city"] + LOCATIONS["country"] + LOCATIONS["region"]
        )
        unknown = [
            loc for loc in all_locs
            if not is_known_location(loc)
        ]
        coverage = (len(all_locs) - len(unknown)) / len(all_locs) * 100
        print(f"[KB self-test] NER vocab coverage: "
              f"{len(all_locs) - len(unknown)} / {len(all_locs)} "
              f"({coverage:.1f}%)")
        if unknown:
            print(f"[KB self-test] Unknown to KB ({len(unknown)}): {unknown}")
    except Exception as e:
        print(f"[KB self-test] (skipped NER vocab check: {e})")

    print("[KB self-test] ALL ASSERTIONS PASSED")


if __name__ == "__main__":
    _self_test()
