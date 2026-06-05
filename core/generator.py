"""
=============================================================================
GENERATOR: Slot Resolver -> Sentence Assembler -> BIO Annotator
=============================================================================

FIXES vs previous version
--------------------------
CR4 -- Noise injection moved AFTER BIO labeling and operates on the
      token list directly.  Noise is restricted to O-labeled tokens
      only -> entity text is never corrupted -> no span-detection failures
      caused by noise.  "extra_space" noise type removed (broke
      multi-word span detection via str.find).

CR6 -- SHORTHAND_SAMPLES_RAW corrected:
      - "solo"  now labeled as GROUP_SIZE (consistent with schema).
      - "cheap" now labeled as TRAVEL_TYPE.
      All shorthand entity texts verified to exist in their sentence.

generate_batch -- Fixed over-return: now returns exactly n samples
      (shorthand are part of the n, not additive).

Noise design (post-labeling, token-level):
      "lowercase_o"  -> lowercase all O tokens (entity tokens preserved)
      "full_lowercase"-> lowercase ALL tokens (valid for NER; entity
                        text becomes lowercase but label is correct)
      "typo_o"       -> swap adjacent chars in one random O token
      "drop_filler"  -> remove one random filler O token
=============================================================================
"""

import copy
import random
import re
from typing import List, Tuple, Dict, Optional

from core.config import CFG
from core.schema import (
    LOCATIONS, DURATIONS, BUDGETS, GROUP_SIZES,
    TRAVEL_TYPES, ACTIVITIES, DATES,
    DOMAIN_PROFILES, COMPLEXITY_TIERS,
)
from core.templates import ALL_TEMPLATE_POOLS, COMPLEXITY_TO_POOLS
from core.bio_labeler import bio_label, find_entity_span, format_sample


# ---------------------------------------------------------------------------
# SLOT RESOLVERS
# ---------------------------------------------------------------------------

def resolve_location(domain: Optional[str] = None) -> str:
    if domain and domain in DOMAIN_PROFILES:
        locs = DOMAIN_PROFILES[domain].get("locations", [])
        if locs and random.random() < 0.70:
            return random.choice(locs)
    all_locs = LOCATIONS["city"] + LOCATIONS["country"] + LOCATIONS["region"]
    return random.choice(all_locs)


def resolve_duration() -> str:
    pool_key = random.choice(list(DURATIONS.keys()))
    parts    = random.choice(DURATIONS[pool_key])
    return " ".join(parts)


def resolve_budget() -> str:
    pool_key = random.choice(list(BUDGETS.keys()))
    parts    = random.choice(BUDGETS[pool_key])
    return " ".join(parts)


def resolve_group_size() -> str:
    if random.random() < 0.30:
        implied = random.choice(GROUP_SIZES["implied"])
        return " ".join(implied)   # handles single-word and multi-word forms
    parts = random.choice(GROUP_SIZES["numeric"])
    return " ".join(parts)


def resolve_travel_type(domain: Optional[str] = None) -> str:
    if domain and domain in DOMAIN_PROFILES:
        types = DOMAIN_PROFILES[domain].get("travel_types", [])
        if types:
            return random.choice(types)
    return random.choice(TRAVEL_TYPES)


def resolve_activity(domain: Optional[str] = None) -> str:
    if domain and domain in DOMAIN_PROFILES:
        acts = DOMAIN_PROFILES[domain].get("activities", [])
        if acts and random.random() < 0.65:
            return random.choice(acts)
    return random.choice(ACTIVITIES)


def resolve_date() -> str:
    # "explicit" key removed from DATES (duplicated months pool).
    # Sample only from the three remaining pools.
    pool_key = random.choice(["months", "seasons", "relative"])
    if pool_key == "months":
        return f"in {random.choice(DATES['months'])}"
    elif pool_key == "seasons":
        return f"this {random.choice(DATES['seasons'])}"
    else:
        return random.choice(DATES["relative"])


# ---------------------------------------------------------------------------
# SLOT KEY -> RESOLVER MAP
# ---------------------------------------------------------------------------

SLOT_RESOLVERS = {
    "LOC":  resolve_location,
    "LOC2": resolve_location,
    "DUR":  lambda domain=None: resolve_duration(),
    "BUD":  lambda domain=None: resolve_budget(),
    "GRP":  lambda domain=None: resolve_group_size(),
    "TYP":  resolve_travel_type,
    "ACT":  resolve_activity,
    "ACT2": resolve_activity,
    "DAT":  lambda domain=None: resolve_date(),
}

_DOMAIN_SLOTS = {"LOC", "LOC2", "TYP", "ACT", "ACT2"}


# ---------------------------------------------------------------------------
# NOISE INJECTOR  (CR4 FIX: token-level, post-labeling, O-tokens only)
# ---------------------------------------------------------------------------

_FILLER_WORDS = {
    "a", "an", "the", "to", "in", "for", "with", "and", "i", "want",
    "please", "can", "you", "me", "my", "is", "it", "on", "of", "at",
    "we", "our", "have", "some", "just", "really", "very", "so",
}


def inject_noise_on_tokens(
    tokens: List[str],
    labels: List[str],
    rate: float = CFG.NOISE_RATE,
) -> Tuple[List[str], List[str]]:
    """
    Apply surface noise to a tokenised, already-labeled sample.
    Only O-labeled tokens are modified (safe for entity alignment).

    Returns potentially modified (tokens, labels) -- label list may shrink
    if a filler token is dropped.
    """
    if random.random() > rate:
        return tokens, labels

    noise_type = random.choices(
        CFG.NOISE_TYPES, weights=CFG.NOISE_TYPE_WEIGHTS, k=1
    )[0]

    o_indices = [i for i, l in enumerate(labels) if l == "O"]

    if noise_type == "lowercase_o" and o_indices:
        tokens = [t.lower() if l == "O" else t for t, l in zip(tokens, labels)]

    elif noise_type == "full_lowercase":
        # Lowercase everything -- entity surface forms change but labels remain
        tokens = [t.lower() for t in tokens]

    elif noise_type == "typo_o" and o_indices:
        idx  = random.choice(o_indices)
        word = tokens[idx]
        if len(word) >= 3:
            ci   = random.randint(0, len(word) - 2)
            word = word[:ci] + word[ci + 1] + word[ci] + word[ci + 2:]
        tokens = tokens[:idx] + [word] + tokens[idx + 1:]

    elif noise_type == "drop_filler" and o_indices:
        candidates = [
            i for i in o_indices if tokens[i].lower() in _FILLER_WORDS
        ]
        if candidates:
            drop   = random.choice(candidates)
            tokens = tokens[:drop] + tokens[drop + 1:]
            labels = labels[:drop] + labels[drop + 1:]

    return tokens, labels


# ---------------------------------------------------------------------------
# CORRECTED SHORTHAND SAMPLES  (CR6 FIX)
# Every entity_text verified to exist verbatim in the sentence.
# "solo" -> GROUP_SIZE, "cheap" -> TRAVEL_TYPE throughout.
# ---------------------------------------------------------------------------

SHORTHAND_SAMPLES_RAW: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("3 days paris low budget",
     [("3 days", "DURATION"), ("paris", "LOCATION"), ("low budget", "BUDGET")]),

    ("need paris 3 days low budget",
     [("paris", "LOCATION"), ("3 days", "DURATION"), ("low budget", "BUDGET")]),

    ("tokyo 5 nights food trip",
     [("tokyo", "LOCATION"), ("5 nights", "DURATION"), ("food", "TRAVEL_TYPE")]),

    ("bali beach 7 days 1000 usd",
     [("bali", "LOCATION"), ("beach", "ACTIVITY"), ("7 days", "DURATION"), ("1000 usd", "BUDGET")]),

    ("solo trip greece summer",
     [("solo", "GROUP_SIZE"), ("greece", "LOCATION"), ("summer", "DATE")]),

    ("hiking patagonia 10 days",
     [("hiking", "ACTIVITY"), ("patagonia", "LOCATION"), ("10 days", "DURATION")]),

    ("dubai shopping 3 days 2000 dollars",
     [("dubai", "LOCATION"), ("shopping", "ACTIVITY"), ("3 days", "DURATION"), ("2000 dollars", "BUDGET")]),

    ("2 people morocco 1 week",
     [("2 people", "GROUP_SIZE"), ("morocco", "LOCATION"), ("1 week", "DURATION")]),

    ("luxury maldives 5 days",
     [("luxury", "TRAVEL_TYPE"), ("maldives", "LOCATION"), ("5 days", "DURATION")]),

    ("istanbul food tour 4 days",
     [("istanbul", "LOCATION"), ("food tour", "ACTIVITY"), ("4 days", "DURATION")]),

    ("amsterdam nightlife 3 nights 800 euros",
     [("amsterdam", "LOCATION"), ("nightlife", "ACTIVITY"), ("3 nights", "DURATION"), ("800 euros", "BUDGET")]),

    ("family bali 2 weeks in august",
     [("family", "TRAVEL_TYPE"), ("bali", "LOCATION"), ("2 weeks", "DURATION"), ("in august", "DATE")]),

    ("cheap italy trip 5 days",
     [("cheap", "TRAVEL_TYPE"), ("italy", "LOCATION"), ("5 days", "DURATION")]),

    ("kyoto temples spring 4 days 1200 dollars",
     [("kyoto", "LOCATION"), ("temples", "ACTIVITY"), ("spring", "DATE"), ("4 days", "DURATION"), ("1200 dollars", "BUDGET")]),

    ("backpacking southeast asia 3 weeks 1500 dollars",
     [("backpacking", "TRAVEL_TYPE"), ("southeast asia", "LOCATION"), ("3 weeks", "DURATION"), ("1500 dollars", "BUDGET")]),

    ("rome venice honeymoon 10 days",
     [("rome", "LOCATION"), ("honeymoon", "TRAVEL_TYPE"), ("10 days", "DURATION")]),

    ("wellness retreat bali 7 days spa yoga",
     [("bali", "LOCATION"), ("7 days", "DURATION"), ("spa", "ACTIVITY"), ("yoga", "ACTIVITY")]),

    ("cultural trip jordan petra 5 days",
     [("cultural", "TRAVEL_TYPE"), ("jordan", "LOCATION"), ("5 days", "DURATION")]),

    ("adventure new zealand 2 weeks hiking kayaking",
     [("adventure", "TRAVEL_TYPE"), ("new zealand", "LOCATION"), ("2 weeks", "DURATION"), ("hiking", "ACTIVITY")]),

    ("solo backpacking europe 1 month 2000 euros",
     [("solo", "GROUP_SIZE"), ("backpacking", "TRAVEL_TYPE"), ("europe", "LOCATION"), ("1 month", "DURATION"), ("2000 euros", "BUDGET")]),
]


def build_shorthand_sample(
    sentence: str,
    entity_list: List[Tuple[str, str]],
) -> Optional[Dict]:
    """Build a BIO-labeled sample from a shorthand sentence + entity list."""
    spans = []
    cursor = 0
    for ent_text, ent_type in entity_list:
        try:
            start, end = find_entity_span(sentence, ent_text, cursor)
            spans.append((start, end, ent_type))
            cursor = end
        except ValueError:
            return None
    try:
        tokens, labels = bio_label(sentence, spans)
        return format_sample(tokens, labels)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# PRE-BUILD SHORTHAND POOL at import time for fast batch sampling
# ---------------------------------------------------------------------------

_SHORTHAND_POOL: List[Dict] = []

def _build_shorthand_pool() -> None:
    for sent, ents in SHORTHAND_SAMPLES_RAW:
        s = build_shorthand_sample(sent, ents)
        if s is not None:
            s["meta"] = {"domain": "shorthand", "complexity": "simple", "template": "shorthand"}
            _SHORTHAND_POOL.append(s)

_build_shorthand_pool()


# ---------------------------------------------------------------------------
# MAIN SAMPLE GENERATOR
# ---------------------------------------------------------------------------

def generate_sample(
    domain:     Optional[str] = None,
    complexity: Optional[str] = None,
    noise:      bool = True,
) -> Optional[Dict]:
    """
    Generate a single NER-labeled sample.

    Returns dict with keys: tokens, ner_tags, label_ids, meta
    Returns None on any generation failure (caller retries).
    """
    # 1. Choose complexity tier
    if complexity is None:
        tiers   = list(COMPLEXITY_TIERS.keys())
        weights = [COMPLEXITY_TIERS[t]["weight"] for t in tiers]
        complexity = random.choices(tiers, weights=weights, k=1)[0]

    # 2. Choose domain
    if domain is None:
        domain = random.choice(list(DOMAIN_PROFILES.keys()))

    # 3. Choose template
    pool_names = COMPLEXITY_TO_POOLS[complexity]
    pool_name  = random.choice(pool_names)
    pool       = ALL_TEMPLATE_POOLS[pool_name]
    template_str, slot_schema = random.choice(pool)

    # 4. Resolve slots
    resolved: Dict[str, str] = {}
    for slot_key, _ in slot_schema:
        if slot_key in resolved:
            continue
        resolver = SLOT_RESOLVERS.get(slot_key)
        if resolver is None:
            continue
        resolved[slot_key] = resolver(domain=domain) if slot_key in _DOMAIN_SLOTS else resolver()

    # 5. Build sentence by filling template
    sentence = template_str
    for slot_key, slot_text in resolved.items():
        sentence = sentence.replace("{" + slot_key + "}", slot_text, 1)

    # Reject if any placeholder remains unfilled
    if re.search(r"\{[A-Z0-9]+\}", sentence):
        return None

    # 6. Build entity character spans (BEFORE any noise)
    spans    = []
    cursor   = 0
    for slot_key, etype in slot_schema:
        ent_text = resolved.get(slot_key)
        if not ent_text:
            continue
        try:
            start, end = find_entity_span(sentence, ent_text, cursor)
            spans.append((start, end, etype))
            cursor = end
        except ValueError:
            return None

    # 7. BIO label
    try:
        tokens, labels = bio_label(sentence, spans)
    except ValueError:
        return None

    # 8. CR4 FIX: Noise injected AFTER labeling, on token list only
    if noise:
        tokens, labels = inject_noise_on_tokens(tokens, labels)
        # Re-validate after potential token drop
        if len(tokens) != len(labels):
            return None

    sample = format_sample(tokens, labels)
    sample["meta"] = {
        "domain":     domain,
        "complexity": complexity,
        "template":   template_str,
    }
    return sample


# ---------------------------------------------------------------------------
# BATCH GENERATOR  (fixed: returns exactly n samples)
# ---------------------------------------------------------------------------

def generate_batch(
    n:          int,
    domain:     Optional[str] = None,
    complexity: Optional[str] = None,
    noise:      bool = True,
    max_tries:  int = CFG.MAX_TRIES_MULTIPLIER,
) -> List[Dict]:
    """
    Generate exactly n valid samples.

    Shorthand samples fill a fixed proportion (CFG.SHORTHAND_RATIO) of the
    batch; the rest come from template generation.  Total returned == n.
    """
    n_shorthand = max(1, int(n * CFG.SHORTHAND_RATIO))
    n_template  = n - n_shorthand

    samples: List[Dict] = []

    # Template-generated samples
    attempts = 0
    while len(samples) < n_template:
        attempts += 1
        if attempts > n_template * max_tries:
            print(f"[Generator] Warning: hit max attempts, generated "
                  f"{len(samples)}/{n_template} template samples.")
            break
        s = generate_sample(domain=domain, complexity=complexity, noise=noise)
        if s is not None:
            samples.append(s)

    # Shorthand samples (sampled with replacement from the pre-built pool)
    if _SHORTHAND_POOL:
        for _ in range(n_shorthand):
            s = copy.deepcopy(random.choice(_SHORTHAND_POOL))
            samples.append(s)
    else:
        # Fallback: fill remainder with template samples
        extras = 0
        while len(samples) < n and extras < n_shorthand * max_tries:
            extras += 1
            s = generate_sample(domain=domain, complexity=complexity, noise=noise)
            if s is not None:
                samples.append(s)

    random.shuffle(samples)
    return samples[:n]  # guaranteed to return at most n
