"""
=============================================================================
PUBLIC DATASET INTEGRATION: ATIS + SNIPS
=============================================================================

Purpose
-------
Load ATIS and SNIPS NER datasets from HuggingFace Hub, map their slot
labels to the project entity schema, convert to BIO format, and return
sample dicts compatible with the rest of the pipeline.

Entity mapping rationale
------------------------
ATIS slot labels -> project schema:
    city_name, *city_name, airport_name, state_name, country_name,
    airport_code, city_name_from, city_name_to -> LOCATION

    depart_date.*, arrive_date.*, date_relative,
    today_relative, month_name, day_name -> DATE

    period_of_stay -> DURATION

    cost_relative, fare_amount, fare_basis_code (partial) -> BUDGET

    flight_mod, airline_name, flight_number, aircraft_code,
    meal, meal_description, transport_type, etc. -> O (out of schema)

SNIPS built-in intents:
    SNIPS entities vary significantly by intent.  Relevant mappings:
    "playlist", "genre", "artist" -> O
    "geographic_poi", "city", "country", "region" -> LOCATION
    "timeRange", "startDate", "endDate" -> DATE
    "object_name" -> context-dependent, mostly O

    SNIPS NER quality is lower than ATIS for travel entities.
    We apply conservative mapping and discard uncertain entities.

Format guarantee
----------------
All returned samples have the same dict structure as synthetic samples:
    {
        "tokens":    List[str],
        "ner_tags":  List[str],    BIO labels from ENTITY_TYPES
        "label_ids": List[int],
        "meta":      {"domain": str, "complexity": str, "source": str}
    }

Samples with zero labeled entities (all-O) are discarded.
Samples where public label IDs cannot be safely mapped are discarded.
=============================================================================
"""

from typing import List, Dict, Optional, Set
from collections import defaultdict

from core.bio_labeler import LABEL2ID, ENTITY_TYPES, validate_bio_sequence
from core.config import CFG


# ---------------------------------------------------------------------------
# ATIS LABEL MAPPER
# ---------------------------------------------------------------------------

# ATIS uses IOB1/IOB2 labels.  We map ATIS slot names -> project entity types.
# Labels not listed here -> "O" (dropped from annotation).

_ATIS_SLOT_TO_ENTITY = {
    # LOCATION — city / airport / region names
    "city_name":                 "LOCATION",
    "fromloc.city_name":         "LOCATION",
    "toloc.city_name":           "LOCATION",
    "stoploc.city_name":         "LOCATION",
    "fromloc.airport_name":      "LOCATION",
    "toloc.airport_name":        "LOCATION",
    "fromloc.state_name":        "LOCATION",
    "toloc.state_name":          "LOCATION",
    "fromloc.country_name":      "LOCATION",
    "toloc.country_name":        "LOCATION",
    "airport_name":              "LOCATION",
    "state_name":                "LOCATION",
    "country_name":              "LOCATION",
    "airport_code":              "LOCATION",
    "city_name_from":            "LOCATION",
    "city_name_to":              "LOCATION",
    # DATE — calendar / relative / day expressions
    "depart_date.month_name":        "DATE",
    "depart_date.day_name":          "DATE",
    "depart_date.day_number":        "DATE",
    "depart_date.year":              "DATE",
    "depart_date.date_relative":     "DATE",
    "depart_date.today_relative":    "DATE",
    "arrive_date.month_name":        "DATE",
    "arrive_date.day_name":          "DATE",
    "arrive_date.day_number":        "DATE",
    "arrive_date.year":              "DATE",
    "arrive_date.date_relative":     "DATE",
    "arrive_date.today_relative":    "DATE",
    "return_date.month_name":        "DATE",
    "return_date.day_name":          "DATE",
    "return_date.day_number":        "DATE",
    "return_date.date_relative":     "DATE",
    "return_date.today_relative":    "DATE",
    "depart_time.period_of_day":     "DATE",
    "arrive_time.period_of_day":     "DATE",
    "date_relative":                 "DATE",
    "today_relative":                "DATE",
    "month_name":                    "DATE",
    "day_name":                      "DATE",
    # DURATION
    "period_of_stay":                "DURATION",
    "connect":                       "DURATION",
    # BUDGET
    "cost_relative":                 "BUDGET",
    "fare_amount":                   "BUDGET",
    "fare_basis_code":               "BUDGET",
    # TRAVEL_TYPE — round trip, one-way
    "round_trip":                    "TRAVEL_TYPE",
    "class_type":                    "TRAVEL_TYPE",
}


def _atis_bio_tag_to_project(atis_tag: str) -> str:
    """
    Convert a single ATIS IOB tag (e.g. 'B-city_name') to a project
    BIO label (e.g. 'B-LOCATION') or 'O'.
    """
    if atis_tag == "O":
        return "O"

    parts = atis_tag.split("-", 1)
    if len(parts) != 2:
        return "O"

    prefix, slot = parts[0], parts[1]
    entity_type = _ATIS_SLOT_TO_ENTITY.get(slot)
    if entity_type is None:
        return "O"

    return f"{prefix}-{entity_type}"


def _fix_bio_transitions(labels: List[str]) -> List[str]:
    """
    After remapping, adjacent tokens that were different ATIS slots but
    both map to the same entity type may produce I- without a preceding B-.
    This pass promotes erroneous I- at the start of an entity to B-.
    """
    fixed = labels[:]
    prev  = "O"
    for i, lab in enumerate(fixed):
        if lab.startswith("I-"):
            etype = lab[2:]
            if prev not in (f"B-{etype}", f"I-{etype}"):
                fixed[i] = f"B-{etype}"   # promote to B-
        prev = fixed[i]
    return fixed


def load_atis_samples(max_samples: int = CFG.MAX_PUBLIC_SAMPLES_PER_SOURCE) -> List[Dict]:
    """
    Load ATIS from HuggingFace (tuetschek/atis).

    Dataset format: each example has
      - 'text':  plain sentence string (whitespace-tokenised)
      - 'slots': space-separated IOB tag string, one tag per whitespace token
                 e.g. "O O B-fromloc.city_name O B-toloc.city_name"

    Returns project-compatible sample dicts, empty list if unavailable.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("[PublicDatasets] 'datasets' not installed. Skipping ATIS.")
        return []

    try:
        print("[PublicDatasets] Loading ATIS...")
        ds = load_dataset("tuetschek/atis", trust_remote_code=True)
    except Exception as e:
        print(f"[PublicDatasets] Could not load ATIS: {e}")
        return []

    all_examples = []
    for split_name in ds:
        all_examples.extend(ds[split_name])

    samples: List[Dict] = []

    for example in all_examples:
        if len(samples) >= max_samples:
            break

        text  = example.get("text", "").strip()
        slots = example.get("slots", "").strip()

        if not text or not slots:
            continue

        tokens    = text.split()
        str_tags  = slots.split()

        if len(tokens) != len(str_tags):
            continue

        # Map ATIS IOB tags to project schema
        project_tags = [_atis_bio_tag_to_project(t) for t in str_tags]
        project_tags = _fix_bio_transitions(project_tags)

        if all(t == "O" for t in project_tags):
            continue

        try:
            validate_bio_sequence(tokens, project_tags)
        except ValueError:
            continue

        s = {
            "tokens":    tokens,
            "ner_tags":  project_tags,
            "label_ids": [LABEL2ID[t] for t in project_tags],
            "meta": {
                "domain":     "atis",
                "complexity": "medium",
                "source":     "public:atis",
            },
        }
        samples.append(s)

    print(f"[PublicDatasets] ATIS: loaded {len(samples)} usable samples.")
    return samples


# ---------------------------------------------------------------------------
# SNIPS LABEL MAPPER
# ---------------------------------------------------------------------------

# SNIPS entity names -> project entity types (conservative subset)
_SNIPS_ENTITY_TO_PROJECT = {
    # Location
    "geographic_poi":  "LOCATION",
    "city":            "LOCATION",
    "country":         "LOCATION",
    "region":          "LOCATION",
    "state":           "LOCATION",
    # Date / time
    "timeRange":       "DATE",
    "startDate":       "DATE",
    "endDate":         "DATE",
    "datetime":        "DATE",
    "date":            "DATE",
}


def _snips_tag_to_project(snips_tag: str) -> str:
    if snips_tag == "O":
        return "O"
    parts = snips_tag.split("-", 1)
    if len(parts) != 2:
        return "O"
    prefix, entity = parts[0], parts[1]
    mapped = _SNIPS_ENTITY_TO_PROJECT.get(entity)
    return f"{prefix}-{mapped}" if mapped else "O"


def load_snips_samples(max_samples: int = CFG.MAX_PUBLIC_SAMPLES_PER_SOURCE) -> List[Dict]:
    """
    NOTE: The publicly available 'snips_built_in_intents' HuggingFace dataset
    contains only intent classification labels (no slot/NER annotations).
    A proper SNIPS NER dataset with slot filling annotations is not available
    on HuggingFace Hub without authentication.

    This function returns an empty list and logs a clear explanation.
    The pipeline compensates with higher synthetic generation volume.
    """
    print("[PublicDatasets] SNIPS: skipped -- 'snips_built_in_intents' on HuggingFace "
          "provides intent-classification labels only (no slot/NER annotations). "
          "Compensating with higher synthetic generation volume.")
    return []


# ---------------------------------------------------------------------------
# MERGE UTILITY  (with cross-source deduplication)
# ---------------------------------------------------------------------------

def merge_with_dedup(
    synthetic: List[Dict],
    public:    List[Dict],
) -> List[Dict]:
    """
    Merge synthetic and public-dataset samples with exact deduplication.

    Synthetic samples take priority: if a public-dataset sentence matches
    an existing synthetic sentence (case-insensitive, lowercased), the
    public sample is discarded.

    Returns the merged deduplicated list (synthetic first, then public).
    """
    seen: Set[str] = {" ".join(s["tokens"]).lower().strip() for s in synthetic}

    unique_public: List[Dict] = []
    for s in public:
        key = " ".join(s["tokens"]).lower().strip()
        if key not in seen:
            seen.add(key)
            unique_public.append(s)

    merged = synthetic + unique_public
    print(
        f"[PublicDatasets] Merge: {len(synthetic)} synthetic + "
        f"{len(unique_public)} unique public = {len(merged)} total"
    )
    return merged


# ---------------------------------------------------------------------------
# CONVENIENCE: load all configured public datasets
# ---------------------------------------------------------------------------

def load_all_public_samples() -> List[Dict]:
    """Load and merge all configured public dataset sources."""
    samples: List[Dict] = []

    if CFG.USE_ATIS:
        samples.extend(load_atis_samples())

    if CFG.USE_SNIPS:
        samples.extend(load_snips_samples())

    # Deduplicate within public samples
    seen: Set[str] = set()
    unique: List[Dict] = []
    for s in samples:
        key = " ".join(s["tokens"]).lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(s)

    print(f"[PublicDatasets] Total unique public samples: {len(unique)}")
    return unique
