"""
=============================================================================
FEASIBILITY MODEL — FEATURE EXTRACTOR
=============================================================================

Converts a NER pipeline output into a deterministic feature vector that the
XGBoost classifier and rule engine consume.

Input
-----
The NER pipeline (`pipeline("ner", ..., aggregation_strategy="simple")`)
returns a list of span dicts:

    [
      {"entity_group": "LOCATION",    "word": "Paris",   "score": 0.99},
      {"entity_group": "DURATION",    "word": "7-day",   "score": 1.00},
      {"entity_group": "GROUP_SIZE",  "word": "2 people","score": 1.00},
      {"entity_group": "BUDGET",      "word": "$",       "score": 0.99},
      {"entity_group": "BUDGET",      "word": "2000",    "score": 0.88},
      {"entity_group": "DATE",        "word": "in July", "score": 0.99},
    ]

This module also accepts:
- A flat dict ``{"LOCATION": "Paris", ...}`` for tests.
- An empty list (graceful: returns all-defaults vector).

Output
------
``extract_features(ner_output)`` returns:

    {
      "features":      Dict[str, float],   # 22 named features
      "vector":        np.ndarray,         # ordered to FEATURE_ORDER
      "feature_names": List[str],
      "parsed":        Dict[str, Any],     # canonical resolved entities
                                           #   used by the rule engine
    }

Sentinels
---------
-1   ->  "no constraint" / unknown for tri-state features
        (location_type, travel_type_id, date_type,
         season/activity/duration_destination_match)
0    ->  has_X presence flag is False -> the corresponding numeric field
        is also 0
=============================================================================
"""

from __future__ import annotations
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from feasibility_model.core.knowledge_base import (
    DEFAULT_COST_TIER,
    DEFAULT_MAX_GROUP,
    DEFAULT_MIN_DAYS,
    LOCATION_TYPE_ID,
    VAGUE_BUDGET_USD,
    date_token_to_months,
    get_cost_tier,
    get_location_type,
    get_max_group_size,
    get_min_daily_budget_usd,
    get_min_days,
    is_activity_match,
    is_known_location,
    is_season_match,
    normalize_location,
    to_usd,
)

# Travel type vocabulary (single source of truth = NER training schema)
try:
    from core.schema import TRAVEL_TYPES as _NER_TRAVEL_TYPES
except Exception:        # pragma: no cover  (running outside the project tree)
    _NER_TRAVEL_TYPES = [
        "honeymoon", "romantic", "adventure", "backpacking", "luxury",
        "budget-friendly", "family", "business", "cultural", "historical",
        "food", "beach", "hiking", "nature", "nightlife", "shopping",
        "wellness", "eco", "road trip", "cruise", "solo travel",
        "educational", "spiritual", "volunteer", "photography",
    ]

TRAVEL_TYPE_TO_ID: Dict[str, int] = {t.lower(): i for i, t in enumerate(_NER_TRAVEL_TYPES)}


# ---------------------------------------------------------------------------
# FEATURE ORDER  (single source of truth for vector layout)
# ---------------------------------------------------------------------------

FEATURE_ORDER: Tuple[str, ...] = (
    # ---- raw NER presence + values ----
    "has_location",
    "location_type",
    "has_duration",
    "duration_days",
    "has_budget",
    "budget_usd",
    "has_group_size",
    "group_size_n",
    "has_travel_type",
    "travel_type_id",
    "has_activity",
    "activity_count",
    "has_date",
    "date_type",
    # ---- derived ----
    "budget_per_person_per_day",
    "entity_count",
    "travel_type_budget_match",
    "destination_cost_tier",
    "season_destination_match",
    "activity_destination_match",
    "duration_destination_match",
    "location_known",
)
NUM_FEATURES: int = len(FEATURE_ORDER)


# ---------------------------------------------------------------------------
# HELPER PARSERS
# ---------------------------------------------------------------------------

# words to numbers (used by duration / group_size parsers)
_WORD_TO_INT: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "twenty": 20, "thirty": 30,
}

# duration aliases (single token -> days)
_DURATION_ALIAS: Dict[str, int] = {
    "overnight":     1,
    "weekend":       2,
    "long weekend": 3,
    "week":          7,
    "fortnight":    14,
    "month":        30,
    "year":        365,
}

# group-size aliases (single phrase -> count)
_GROUP_SIZE_ALIAS: Dict[str, int] = {
    "solo":             1,
    "alone":            1,
    "by myself":        1,
    "just me":          1,
    "on my own":        1,
    "a solo traveler":  1,
    "couple":           2,
    "a couple":         2,
    "two couples":      4,
    "small group":      4,
    "a small group":    4,
    "family":           4,
    "a family":         4,
    "group":            5,
    "a group":          5,
    "group of friends": 5,
    "a group of friends": 5,
    "some friends":     4,
    "friends":          4,
}


def _to_int_token(tok: str) -> Optional[int]:
    """Convert ``"5"``, ``"five"`` or ``"a"``/``"an"`` into an integer.
    Returns ``None`` if not parseable."""
    if not tok:
        return None
    tok = tok.lower().strip()
    if tok in ("a", "an"):
        return 1
    if tok.isdigit():
        return int(tok)
    return _WORD_TO_INT.get(tok)


# ---------------------------------------------------------------------------
# 1.  DURATION PARSER  ->  integer days
# ---------------------------------------------------------------------------

_DUR_PATTERN = re.compile(
    r"(?P<num>\d+|[a-z]+)[\s-]+(?P<unit>day|days|night|nights|week|weeks|"
    r"month|months|year|years)\b",
    re.IGNORECASE,
)


def parse_duration(text: str) -> Optional[int]:
    """
    Parse a NER DURATION span (joined if multi-span) into integer days.

    Examples
    --------
    "7 days"           -> 7
    "7-day"            -> 7
    "1 week"           -> 7
    "two weeks"        -> 14
    "a fortnight"      -> 14
    "long weekend"     -> 3
    "overnight"        -> 1
    "a month"          -> 30
    "10 nights"        -> 10
    "couple of days"   -> 2
    "a few days"       -> 3
    """
    if not text:
        return None
    t = " ".join(text.lower().split())

    # 1. Handle bare aliases
    if t in _DURATION_ALIAS:
        return _DURATION_ALIAS[t]
    for alias, days in _DURATION_ALIAS.items():
        # multi-word aliases must be exact; single-word can have "a "/"the "
        if t == f"a {alias}" or t == f"an {alias}" or t == f"the {alias}":
            return days

    # 2. "couple of days/weeks", "few days"
    m = re.match(r"(?:a |an )?couple of (day|days|week|weeks|month|months)", t)
    if m:
        unit = m.group(1).rstrip("s")
        return {"day": 2, "week": 14, "month": 60}[unit]
    if re.match(r"(?:a |an )?few days", t):
        return 3
    if re.match(r"(?:a |an )?few weeks", t):
        return 21

    # 3. Numeric + unit pattern: "7 days", "two weeks", "10-day"
    match = _DUR_PATTERN.search(t)
    if match:
        n = _to_int_token(match.group("num"))
        if n is None:
            return None
        unit = match.group("unit").rstrip("s")
        if unit == "day":
            return n
        if unit == "night":
            return n
        if unit == "week":
            return n * 7
        if unit == "month":
            return n * 30
        if unit == "year":
            return n * 365

    # 4. last resort: bare integer
    if t.isdigit():
        return int(t)
    return None


# ---------------------------------------------------------------------------
# 2.  BUDGET PARSER  ->  USD float
# ---------------------------------------------------------------------------

# pre-built regex of all known currency tokens (longest-first to match
# "us dollars" before "us")
_CURRENCY_TOKENS = sorted(
    set(VAGUE_BUDGET_USD.keys()) | set([
        "usd", "us dollar", "us dollars", "$", "dollar", "dollars",
        "buck", "bucks",
        "eur", "euro", "euros", "€",
        "gbp", "pound", "pounds", "sterling", "£",
        "jpy", "yen", "¥", "cny", "yuan", "rmb",
        "inr", "rupee", "rupees",
        "aud", "cad", "nzd", "chf",
        "aed", "dirham", "dirhams", "sar", "riyal", "riyals", "qar",
        "thb", "baht", "myr", "ringgit",
        "sgd", "hkd", "krw", "won", "vnd", "dong", "idr", "rupiah",
        "egp", "mad", "mxn", "peso", "pesos",
        "brl", "real", "reais", "ars", "zar", "rand", "try", "lira",
        "swiss franc", "swiss francs",
        "australian dollar", "australian dollars",
        "canadian dollar", "canadian dollars",
        "new zealand dollar", "new zealand dollars",
        "singapore dollar", "hong kong dollar",
        "egyptian pound",
    ]),
    key=len,
    reverse=True,
)
_CURRENCY_RE = re.compile(
    r"(?P<amount>\d[\d,\.]*)\s*(?P<curr>"
    + "|".join(re.escape(c) for c in _CURRENCY_TOKENS) + r")\b",
    re.IGNORECASE,
)
_CURRENCY_RE_PREFIX = re.compile(
    r"(?P<curr>[$€£¥])\s*(?P<amount>\d[\d,\.]*)",
)
_AMOUNT_RE = re.compile(r"\d[\d,\.]*")


def parse_budget(text: str) -> Optional[float]:
    """
    Parse a NER BUDGET span into USD.  Handles:

    - prefix symbols  ``"$2000"``  ``"€1500"``
    - suffix names    ``"2000 dollars"``  ``"5000 dirhams"``
    - vague phrasing  ``"tight budget"``  ``"shoestring"``  ``"unlimited"``
    - bare amount     ``"500"``         (assumed USD)

    Returns ``None`` only when no numeric or vague keyword can be found.
    """
    if not text:
        return None
    t = " ".join(str(text).lower().split()).replace(",", "")

    # 1. Vague phrasing
    for kw, val in VAGUE_BUDGET_USD.items():
        if kw in t.split() or t == kw or t.startswith(f"{kw} ") or t.endswith(f" {kw}"):
            return float(val)

    # 2. Prefix symbol form: "$2000" / "€ 1500"
    m = _CURRENCY_RE_PREFIX.search(t)
    if m:
        amt = _safe_float(m.group("amount"))
        if amt is not None:
            converted = to_usd(amt, m.group("curr"))
            if converted is not None:
                return converted

    # 3. Amount + currency token
    m = _CURRENCY_RE.search(t)
    if m:
        amt = _safe_float(m.group("amount"))
        if amt is not None:
            converted = to_usd(amt, m.group("curr"))
            if converted is not None:
                return converted

    # 4. Bare integer  -> assume USD
    m = _AMOUNT_RE.search(t)
    if m:
        amt = _safe_float(m.group(0))
        if amt is not None:
            return amt

    return None


def _safe_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 3.  GROUP SIZE PARSER
# ---------------------------------------------------------------------------

def parse_group_size(text: str) -> Optional[int]:
    """
    Parse a NER GROUP_SIZE span into an integer count.

    Examples
    --------
    "2 people"          -> 2
    "5 travelers"       -> 5
    "a couple"          -> 2
    "a family"          -> 4
    "a family of 6"     -> 6
    "solo"              -> 1
    "by myself"         -> 1
    "two couples"       -> 4
    """
    if not text:
        return None
    t = " ".join(str(text).lower().split())

    # 1. "family of N" / "group of N"
    m = re.match(r"(?:a |the )?(?:family|group|party) of (\d+|[a-z]+)", t)
    if m:
        n = _to_int_token(m.group(1))
        if n:
            return n

    # 2. Direct alias match
    if t in _GROUP_SIZE_ALIAS:
        return _GROUP_SIZE_ALIAS[t]

    # 3. Number + unit: "2 people", "five travelers", "3 adults"
    m = re.match(
        r"(?P<num>\d+|[a-z]+)\s+(?:people|persons|travelers|travellers|"
        r"adults|guests|of us|of\s+us)",
        t,
    )
    if m:
        n = _to_int_token(m.group("num"))
        if n:
            return n

    # 4. Match alias as substring
    for alias, count in _GROUP_SIZE_ALIAS.items():
        if alias in t:
            return count

    # 5. Bare number
    if t.isdigit():
        return int(t)
    return None


# ---------------------------------------------------------------------------
# 4.  TRAVEL TYPE PARSER
# ---------------------------------------------------------------------------

def parse_travel_type(text: str) -> Tuple[Optional[str], int]:
    """
    Returns ``(canonical_type, type_id)``.

    The canonical type is the lowercase entry from the NER `TRAVEL_TYPES`
    list.  ``type_id`` is the index into that list, or ``-1`` if unknown.
    """
    if not text:
        return None, -1
    t = " ".join(str(text).lower().split())

    # exact match
    if t in TRAVEL_TYPE_TO_ID:
        return t, TRAVEL_TYPE_TO_ID[t]

    # substring containment ("luxury beach" -> "luxury")
    for tt, idx in TRAVEL_TYPE_TO_ID.items():
        if tt in t.split() or tt == t or f" {tt} " in f" {t} ":
            return tt, idx

    return None, -1


# ---------------------------------------------------------------------------
# 5.  DATE TYPE CLASSIFIER
# ---------------------------------------------------------------------------

# keep aligned with knowledge_base.MONTH_NAME_TO_INT / SEASON_TO_MONTHS
_MONTH_NAMES = {
    "january", "jan", "february", "feb", "march", "mar", "april", "apr",
    "may", "june", "jun", "july", "jul", "august", "aug",
    "september", "sep", "sept", "october", "oct", "november", "nov",
    "december", "dec",
}
_SEASON_NAMES = {"spring", "summer", "autumn", "fall", "winter"}

DATE_TYPE_ID: Dict[str, int] = {"month": 0, "season": 1, "relative": 2}


def parse_date_type(text: str) -> Tuple[int, Set[int]]:
    """
    Classify a NER DATE span and resolve to integer months.

    Returns ``(type_id, months)`` where ``type_id`` is:
        0 -> month name
        1 -> season
        2 -> relative ("next month", "during Christmas")
       -1 -> unknown / unparseable

    ``months`` is the integer set of months covered (may be empty for
    relative spans we cannot resolve to a specific window).
    """
    if not text:
        return -1, set()
    t = " ".join(str(text).lower().split())
    months = date_token_to_months(t)

    # Determine type
    words = set(re.findall(r"[a-z]+", t))
    if words & _MONTH_NAMES:
        return DATE_TYPE_ID["month"], months
    if words & _SEASON_NAMES:
        return DATE_TYPE_ID["season"], months
    # default to relative (next/over/during/this/the)
    return DATE_TYPE_ID["relative"], months


# ---------------------------------------------------------------------------
# 6.  NER OUTPUT NORMALISER
# ---------------------------------------------------------------------------

_ENTITY_TYPES = ("LOCATION", "DURATION", "BUDGET", "GROUP_SIZE",
                 "TRAVEL_TYPE", "ACTIVITY", "DATE")


def _coalesce_ner_output(ner_output: Union[List[Dict], Dict]) -> Dict[str, List[str]]:
    """
    Normalise the NER output into ``{entity_type: [str spans]}`` lists.

    Accepts either:
    - A list of HF pipeline span dicts with keys ``entity_group``/``word``.
    - A flat dict ``{"LOCATION": "Paris", ...}`` (for tests).
    """
    out: Dict[str, List[str]] = {t: [] for t in _ENTITY_TYPES}

    if not ner_output:
        return out

    # Dict form
    if isinstance(ner_output, dict):
        for k, v in ner_output.items():
            key = str(k).upper().strip()
            if key not in out:
                continue
            if isinstance(v, list):
                out[key].extend(str(x).strip() for x in v if x)
            elif v:
                out[key].append(str(v).strip())
        return out

    # List of span dicts
    for span in ner_output:
        if not isinstance(span, dict):
            continue
        etype = (span.get("entity_group")
                 or span.get("entity")
                 or span.get("type")
                 or "")
        etype = str(etype).upper().strip()
        # Strip "B-" / "I-" prefix only (NOT individual chars).
        # NB: str.lstrip("BI-") would strip any of {B,I,-} repeatedly, which
        # corrupts "BUDGET" -> "UDGET", so do it explicitly.
        if etype.startswith(("B-", "I-")):
            etype = etype[2:]
        if etype not in out:
            continue
        word = (span.get("word") or span.get("text") or "").strip()
        if word:
            out[etype].append(word)
    return out


# ---------------------------------------------------------------------------
# 7.  PUBLIC API
# ---------------------------------------------------------------------------

def extract_features(ner_output: Union[List[Dict], Dict]) -> Dict[str, Any]:
    """
    Convert a NER pipeline output into the feature dict + numpy vector
    consumed by the feasibility classifier.

    Returns
    -------
    dict with keys:
        features      - dict[str, float] keyed by FEATURE_ORDER
        vector        - np.ndarray, shape (NUM_FEATURES,)
        feature_names - list[str], same order as ``vector``
        parsed        - dict of canonical resolved values used by the
                        downstream rule engine
    """
    spans = _coalesce_ner_output(ner_output)

    # ---- 1. LOCATION --------------------------------------------------
    loc_text       = spans["LOCATION"][0] if spans["LOCATION"] else None
    has_location   = 1 if loc_text else 0
    location_known = 1 if (loc_text and is_known_location(loc_text)) else 0
    location_type  = -1
    if loc_text:
        ltype = get_location_type(loc_text)
        location_type = LOCATION_TYPE_ID.get(ltype, -1) if ltype else -1
    location_canonical = normalize_location(loc_text or "")

    # ---- 2. DURATION --------------------------------------------------
    dur_text     = " ".join(spans["DURATION"]) if spans["DURATION"] else None
    duration_days = parse_duration(dur_text) if dur_text else None
    has_duration = 1 if duration_days else 0
    duration_days_v = float(duration_days) if duration_days else 0.0

    # ---- 3. BUDGET ----------------------------------------------------
    bud_text   = " ".join(spans["BUDGET"]) if spans["BUDGET"] else None
    budget_usd = parse_budget(bud_text) if bud_text else None
    has_budget = 1 if budget_usd is not None else 0
    budget_usd_v = float(budget_usd) if budget_usd is not None else 0.0

    # ---- 4. GROUP SIZE ------------------------------------------------
    grp_text       = " ".join(spans["GROUP_SIZE"]) if spans["GROUP_SIZE"] else None
    group_size_n   = parse_group_size(grp_text) if grp_text else None
    has_group_size = 1 if group_size_n else 0
    group_size_v   = float(group_size_n) if group_size_n else 0.0

    # ---- 5. TRAVEL TYPE ----------------------------------------------
    tt_text  = spans["TRAVEL_TYPE"][0] if spans["TRAVEL_TYPE"] else None
    travel_type, travel_type_id = parse_travel_type(tt_text) if tt_text else (None, -1)
    has_travel_type = 1 if travel_type else 0

    # ---- 6. ACTIVITY -------------------------------------------------
    activities       = [a.lower().strip() for a in spans["ACTIVITY"] if a]
    activities       = list(dict.fromkeys(activities))   # preserve order, dedupe
    activity_count   = len(activities)
    activity_count_v = min(activity_count, 2)            # cap as per spec
    has_activity     = 1 if activity_count else 0

    # ---- 7. DATE -----------------------------------------------------
    date_text   = " ".join(spans["DATE"]) if spans["DATE"] else None
    date_type   = -1
    date_months: Set[int] = set()
    if date_text:
        date_type, date_months = parse_date_type(date_text)
    has_date = 1 if date_text else 0

    # ---- 8. DERIVED FEATURES ----------------------------------------

    # entity_count (# distinct entity types present)
    presence_flags = [
        has_location, has_duration, has_budget, has_group_size,
        has_travel_type, has_activity, has_date,
    ]
    entity_count = sum(presence_flags)

    # budget per person per day
    if has_budget and has_duration and has_group_size and group_size_n and duration_days:
        bppd = budget_usd_v / float(group_size_n) / float(duration_days)
    else:
        bppd = 0.0

    # destination cost tier
    cost_tier = get_cost_tier(loc_text) if has_location else DEFAULT_COST_TIER

    # travel_type_budget_match
    #   1 -> no constraint or match
    #   0 -> luxury+low or shoestring+luxury-tier-destination etc.
    travel_type_budget_match = 1
    if has_travel_type and has_budget and bppd > 0:
        if travel_type == "luxury" and bppd < 200:
            travel_type_budget_match = 0
        elif travel_type in ("backpacking", "budget-friendly") and bppd > 400:
            travel_type_budget_match = 0

    # season_destination_match
    if has_location and date_months:
        sdm = is_season_match(loc_text, date_months)
        season_match = -1 if sdm is None else (1 if sdm else 0)
    else:
        season_match = -1

    # activity_destination_match
    #   any incompatible activity -> 0
    #   any True + no incompatibilities -> 1
    #   no info -> -1
    if has_location and has_activity:
        results = [is_activity_match(loc_text, a) for a in activities]
        if any(r is False for r in results):
            activity_match = 0
        elif any(r is True for r in results):
            activity_match = 1
        else:
            activity_match = -1
    else:
        activity_match = -1

    # duration_destination_match
    if has_location and has_duration:
        min_d = get_min_days(loc_text)
        duration_match = 1 if duration_days_v >= min_d else 0
    else:
        duration_match = -1

    # ---- 9. ASSEMBLE -------------------------------------------------
    features: Dict[str, float] = {
        "has_location":           float(has_location),
        "location_type":          float(location_type),
        "has_duration":           float(has_duration),
        "duration_days":          float(duration_days_v),
        "has_budget":             float(has_budget),
        "budget_usd":             float(budget_usd_v),
        "has_group_size":         float(has_group_size),
        "group_size_n":           float(group_size_v),
        "has_travel_type":        float(has_travel_type),
        "travel_type_id":         float(travel_type_id),
        "has_activity":           float(has_activity),
        "activity_count":         float(activity_count_v),
        "has_date":               float(has_date),
        "date_type":              float(date_type),
        "budget_per_person_per_day": float(bppd),
        "entity_count":           float(entity_count),
        "travel_type_budget_match": float(travel_type_budget_match),
        "destination_cost_tier":  float(cost_tier),
        "season_destination_match":  float(season_match),
        "activity_destination_match": float(activity_match),
        "duration_destination_match": float(duration_match),
        "location_known":         float(location_known),
    }

    vector = np.array([features[name] for name in FEATURE_ORDER], dtype=np.float32)

    parsed: Dict[str, Any] = {
        "location":           loc_text,
        "location_canonical": location_canonical,
        "location_type":      get_location_type(loc_text) if has_location else None,
        "location_known":     bool(location_known),
        "duration_days":      duration_days,
        "budget_usd":         budget_usd,
        "group_size":         group_size_n,
        "travel_type":        travel_type,
        "activities":         activities,
        "date_text":          date_text,
        "date_months":        date_months,
        "date_type":          date_type,
        "cost_tier":          cost_tier,
        "min_daily_budget":   get_min_daily_budget_usd(loc_text) if has_location else None,
        "min_days":           get_min_days(loc_text) if has_location else None,
        "max_group_size":     get_max_group_size(travel_type) if has_travel_type else DEFAULT_MAX_GROUP,
        "budget_per_person_per_day": bppd if bppd > 0 else None,
    }

    return {
        "features":      features,
        "vector":        vector,
        "feature_names": list(FEATURE_ORDER),
        "parsed":        parsed,
    }


# ---------------------------------------------------------------------------
# 8.  __all__
# ---------------------------------------------------------------------------

__all__ = [
    "FEATURE_ORDER", "NUM_FEATURES",
    "TRAVEL_TYPE_TO_ID", "DATE_TYPE_ID",
    "parse_duration", "parse_budget", "parse_group_size",
    "parse_travel_type", "parse_date_type",
    "extract_features",
]


# ---------------------------------------------------------------------------
# 9.  SELF-TEST
# ---------------------------------------------------------------------------

def _self_test() -> None:
    print("[FE self-test] starting ...")

    # --- duration parser ---
    assert parse_duration("7 days") == 7
    assert parse_duration("7-day") == 7
    assert parse_duration("1 week") == 7
    assert parse_duration("2 weeks") == 14
    assert parse_duration("two weeks") == 14
    assert parse_duration("a fortnight") == 14
    assert parse_duration("a long weekend") == 3
    assert parse_duration("long weekend") == 3
    assert parse_duration("overnight") == 1
    assert parse_duration("a month") == 30
    assert parse_duration("10 nights") == 10
    assert parse_duration("a few days") == 3
    assert parse_duration("couple of weeks") == 14
    assert parse_duration("garbage") is None
    assert parse_duration("") is None

    # --- budget parser ---
    assert parse_budget("$2000") == 2000.0
    assert parse_budget("2000 dollars") == 2000.0
    assert parse_budget("3000 USD") == 3000.0
    assert parse_budget("500 bucks") == 500.0
    assert parse_budget("1000 euros") == 1080.0
    assert parse_budget("1000 pounds") == 1270.0
    assert parse_budget("5000 dirhams") == 1350.0
    assert parse_budget("tight budget") == 500.0
    assert parse_budget("shoestring") == 300.0
    assert parse_budget("unlimited") == 15000.0
    assert parse_budget("500") == 500.0
    assert parse_budget("garbage") is None

    # --- group size parser ---
    assert parse_group_size("2 people") == 2
    assert parse_group_size("5 travelers") == 5
    assert parse_group_size("a couple") == 2
    assert parse_group_size("a family") == 4
    assert parse_group_size("a family of 6") == 6
    assert parse_group_size("group of 8") == 8
    assert parse_group_size("solo") == 1
    assert parse_group_size("by myself") == 1
    assert parse_group_size("two couples") == 4
    assert parse_group_size("a small group") == 4
    assert parse_group_size("3 adults") == 3
    assert parse_group_size("garbage") is None

    # --- travel type parser ---
    assert parse_travel_type("honeymoon")[0] == "honeymoon"
    assert parse_travel_type("luxury beach")[0] == "luxury"
    assert parse_travel_type("solo travel")[0] == "solo travel"
    assert parse_travel_type("xxx")[1] == -1

    # --- date type parser ---
    t, m = parse_date_type("July");          assert t == 0 and m == {7}
    t, m = parse_date_type("in July");       assert t == 0 and m == {7}
    t, m = parse_date_type("spring");        assert t == 1 and m == {3, 4, 5}
    t, m = parse_date_type("this summer");   assert t == 1 and m == {6, 7, 8}
    t, m = parse_date_type("during Christmas"); assert t == 2     # relative

    # --- end-to-end on canonical NER pipeline output ---
    ner_out = [
        {"entity_group": "DURATION",   "word": "7-day"},
        {"entity_group": "LOCATION",   "word": "Paris"},
        {"entity_group": "GROUP_SIZE", "word": "2 people"},
        {"entity_group": "BUDGET",     "word": "$"},
        {"entity_group": "BUDGET",     "word": "2000"},
        {"entity_group": "DATE",       "word": "in May"},
        {"entity_group": "TRAVEL_TYPE","word": "romantic"},
    ]
    out = extract_features(ner_out)
    feats = out["features"]
    parsed = out["parsed"]
    assert feats["has_location"] == 1
    assert parsed["location_canonical"] == "paris"
    assert feats["duration_days"] == 7
    assert feats["budget_usd"] == 2000.0
    assert feats["group_size_n"] == 2
    assert parsed["travel_type"] == "romantic"
    assert feats["entity_count"] == 6   # all 7 except ACTIVITY
    assert abs(feats["budget_per_person_per_day"] - (2000 / 2 / 7)) < 1e-6
    assert feats["destination_cost_tier"] == 4          # Paris = tier 4
    assert feats["location_known"] == 1
    assert feats["season_destination_match"] == 1        # Paris in May = best season
    assert out["vector"].shape == (NUM_FEATURES,)

    # Same query in JULY -> outside Paris best months {4,5,6,9,10} -> mismatch
    ner_out_july = [
        *ner_out[:5],
        {"entity_group": "DATE", "word": "in July"},
        ner_out[6],
    ]
    out_july = extract_features(ner_out_july)
    assert out_july["features"]["season_destination_match"] == 0

    # --- empty NER output ---
    out = extract_features([])
    assert out["features"]["entity_count"] == 0
    assert out["features"]["has_location"] == 0
    assert out["features"]["location_type"] == -1
    assert out["features"]["destination_cost_tier"] == DEFAULT_COST_TIER
    assert out["vector"].shape == (NUM_FEATURES,)

    # --- infeasible: $50 to Maldives for 7 days, 2 people ---
    ner_out = [
        {"entity_group": "LOCATION", "word": "the Maldives"},
        {"entity_group": "DURATION", "word": "7 days"},
        {"entity_group": "BUDGET",   "word": "50 dollars"},
        {"entity_group": "GROUP_SIZE", "word": "2 people"},
    ]
    out = extract_features(ner_out)
    assert out["features"]["destination_cost_tier"] == 5
    assert out["features"]["budget_per_person_per_day"] < 5    # ~$3.57/day
    assert out["parsed"]["min_daily_budget"] == 400.0
    # season match for Maldives in (no date) -> -1
    assert out["features"]["season_destination_match"] == -1

    # --- season mismatch: skiing in Bali in February ---
    ner_out = [
        {"entity_group": "LOCATION", "word": "Bali"},
        {"entity_group": "ACTIVITY", "word": "skiing"},
        {"entity_group": "DATE",     "word": "February"},
    ]
    out = extract_features(ner_out)
    assert out["features"]["activity_destination_match"] == 0
    assert out["features"]["season_destination_match"] == 0

    # --- dict input form ---
    out = extract_features({"LOCATION": "Tokyo", "DURATION": "10 days"})
    assert out["features"]["has_location"] == 1
    assert out["features"]["duration_days"] == 10
    assert out["features"]["destination_cost_tier"] == 3

    print("[FE self-test] ALL ASSERTIONS PASSED")


if __name__ == "__main__":
    _self_test()
