"""
=============================================================================
AUGMENTOR: Diversity, Paraphrase, and Balance Systems
=============================================================================

CR1 FIX: All Arabic-influenced / transliterated samples removed entirely.
  The NER model is English-only; Arabic input is handled upstream by a
  translation model.  No Arabic-script or transliterated-Arabic content
  belongs in the NER training data.

Remaining components
--------------------
1. PARAPHRASE AUGMENTOR
   Applies synonym substitution to non-entity filler words after BIO
   labeling.  Works on the token list -- entity tokens are never touched.

2. ENTITY RESAMPLER / BALANCE BOOSTER
   Identifies under-represented entity types in a sample set and
   generates targeted batches guaranteed to contain those types.
   Uses TARGETED_TEMPLATES (English-only, fully slotted).
=============================================================================
"""

import random
import re
from typing import List, Dict, Optional, Tuple

from core.config import CFG
from core.bio_labeler import bio_label, find_entity_span, format_sample, ENTITY_TYPES


# ---------------------------------------------------------------------------
# 1. PARAPHRASE AUGMENTOR
# ---------------------------------------------------------------------------

# Filler-word synonym pools -- operates on O-labeled tokens only.
FILLER_SYNONYMS: Dict[str, List[str]] = {
    "want":       ["need", "would like", "am looking for", "hope to", "wish to"],
    "planning":   ["organizing", "arranging", "thinking about", "considering"],
    "trip":       ["vacation", "holiday", "getaway", "journey", "travel"],
    "visit":      ["explore", "discover", "check out", "see", "go to"],
    "help":       ["assist", "guide", "support"],
    "budget":     ["spending limit", "available funds", "total budget", "money"],
    "people":     ["travelers", "adults", "persons", "individuals", "guests"],
    "travelers":  ["people", "adults", "persons", "guests"],
    "looking":    ["searching", "hoping", "wanting", "trying"],
    "plan":       ["organize", "arrange", "set up", "design", "put together"],
    "great":      ["wonderful", "fantastic", "amazing", "perfect", "ideal"],
    "cheap":      ["affordable", "budget-friendly", "inexpensive", "economical"],
    "perfect":    ["ideal", "great", "excellent", "wonderful"],
    "suggest":    ["recommend", "propose", "advise"],
    "find":       ["locate", "discover", "identify", "search for"],
}


def paraphrase_sample(tokens: List[str], labels: List[str]) -> Tuple[List[str], List[str]]:
    """
    Swap one filler phrase in the O-labeled portion of a sample.
    Entity tokens (non-O labels) are never touched.

    Returns new (tokens, labels) -- labels may change in length if a
    single-word filler is replaced by a multi-word synonym or vice versa.
    In the multi-token replacement case, extra O labels are inserted.
    """
    result_tokens = tokens[:]
    result_labels = labels[:]

    for i, (tok, lab) in enumerate(zip(result_tokens, result_labels)):
        if lab != "O":
            continue
        lower_tok = tok.lower().rstrip(".,!?;:")
        if lower_tok in FILLER_SYNONYMS:
            replacement = random.choice(FILLER_SYNONYMS[lower_tok])
            rep_tokens  = replacement.split()
            rep_labels  = ["O"] * len(rep_tokens)
            result_tokens = result_tokens[:i] + rep_tokens + result_tokens[i + 1:]
            result_labels = result_labels[:i] + rep_labels + result_labels[i + 1:]
            break  # one substitution per call

    return result_tokens, result_labels


def augment_with_paraphrase(samples: List[Dict], n: int) -> List[Dict]:
    """
    Generate n new samples by paraphrasing randomly chosen existing ones.
    Only generates from samples that contain at least one O token.
    """
    paraphrased: List[Dict] = []
    candidates = [s for s in samples if "O" in s["ner_tags"]]
    if not candidates:
        return []

    from core.bio_labeler import LABEL2ID, validate_bio_sequence
    attempts = 0
    while len(paraphrased) < n and attempts < n * 5:
        attempts += 1
        base = random.choice(candidates)
        new_toks, new_labs = paraphrase_sample(base["tokens"][:], base["ner_tags"][:])
        try:
            validate_bio_sequence(new_toks, new_labs)
        except ValueError:
            continue
        s = {
            "tokens":    new_toks,
            "ner_tags":  new_labs,
            "label_ids": [LABEL2ID[l] for l in new_labs],
            "meta": {
                "domain":     base.get("meta", {}).get("domain", "paraphrase"),
                "complexity": base.get("meta", {}).get("complexity", "medium"),
                "template":   "paraphrase",
            },
        }
        paraphrased.append(s)

    return paraphrased


# ---------------------------------------------------------------------------
# 2. TARGETED ENTITY BOOST TEMPLATES
# Guarantees the under-represented entity type appears in each sample.
# ---------------------------------------------------------------------------

TARGETED_TEMPLATES: Dict[str, List[Tuple[str, List[Tuple[str, str]]]]] = {
    "DATE": [
        ("I want to go to {LOC} in {DAT}",              [("LOC","LOCATION"),("DAT","DATE")]),
        ("Planning a trip {DAT}",                        [("DAT","DATE")]),
        ("{DAT} is when I want to visit {LOC}",          [("DAT","DATE"),("LOC","LOCATION")]),
        ("book me something for {DAT}",                  [("DAT","DATE")]),
        ("trip to {LOC} {DAT} for {DUR}",               [("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION")]),
        ("I want a {TYP} vacation {DAT}",               [("TYP","TRAVEL_TYPE"),("DAT","DATE")]),
        ("is {DAT} a good time for {LOC}?",             [("DAT","DATE"),("LOC","LOCATION")]),
        ("available {DAT} for {DUR} trip",              [("DAT","DATE"),("DUR","DURATION")]),
        ("flying to {LOC} {DAT}, need {DUR} itinerary", [("LOC","LOCATION"),("DAT","DATE"),("DUR","DURATION")]),
        ("{GRP} travelling to {LOC} {DAT}",             [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DAT","DATE")]),
    ],
    "GROUP_SIZE": [
        ("traveling with {GRP}",                         [("GRP","GROUP_SIZE")]),
        ("{GRP} looking for a trip to {LOC}",           [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
        ("we are {GRP} planning {LOC}",                 [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
        ("need a trip for {GRP} to {LOC} under {BUD}", [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("BUD","BUDGET")]),
        ("{GRP} want to visit {LOC} for {DUR}",         [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DUR","DURATION")]),
        ("I'm traveling as {GRP}",                      [("GRP","GROUP_SIZE")]),
        ("{GRP} trip to {LOC} {DAT}",                   [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DAT","DATE")]),
        ("group size is {GRP}, going to {LOC}",         [("GRP","GROUP_SIZE"),("LOC","LOCATION")]),
        ("planning for {GRP} in {LOC} for {DUR}",      [("GRP","GROUP_SIZE"),("LOC","LOCATION"),("DUR","DURATION")]),
        ("{GRP} on a {BUD} budget",                     [("GRP","GROUP_SIZE"),("BUD","BUDGET")]),
    ],
    "ACTIVITY": [
        ("I love {ACT} and want a trip based on that",  [("ACT","ACTIVITY")]),
        ("trip to {LOC} focused on {ACT}",              [("LOC","LOCATION"),("ACT","ACTIVITY")]),
        ("I want to do {ACT} in {LOC}",                [("ACT","ACTIVITY"),("LOC","LOCATION")]),
        ("{ACT} trip to {LOC} for {DUR}",              [("ACT","ACTIVITY"),("LOC","LOCATION"),("DUR","DURATION")]),
        ("planning {ACT} and {ACT2} in {LOC}",        [("ACT","ACTIVITY"),("ACT2","ACTIVITY"),("LOC","LOCATION")]),
        ("best place for {ACT} under {BUD}",           [("ACT","ACTIVITY"),("BUD","BUDGET")]),
        ("is {LOC} good for {ACT}?",                   [("LOC","LOCATION"),("ACT","ACTIVITY")]),
        ("find me a {DUR} trip for {ACT} in {LOC}",   [("DUR","DURATION"),("ACT","ACTIVITY"),("LOC","LOCATION")]),
        ("I'm really into {ACT} and {ACT2}",           [("ACT","ACTIVITY"),("ACT2","ACTIVITY")]),
        ("{GRP} trip focused on {ACT}",                [("GRP","GROUP_SIZE"),("ACT","ACTIVITY")]),
    ],
    "TRAVEL_TYPE": [
        ("I want a {TYP} trip",                         [("TYP","TRAVEL_TYPE")]),
        ("planning a {TYP} vacation to {LOC}",          [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
        ("{TYP} getaway for {DUR}",                     [("TYP","TRAVEL_TYPE"),("DUR","DURATION")]),
        ("I need a {TYP} experience in {LOC}",          [("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
        ("looking for the best {TYP} destination",      [("TYP","TRAVEL_TYPE")]),
        ("{TYP} trip with {GRP}",                       [("TYP","TRAVEL_TYPE"),("GRP","GROUP_SIZE")]),
        ("best {TYP} destinations under {BUD}",         [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
        ("recommend a {TYP} spot for {DUR}",            [("TYP","TRAVEL_TYPE"),("DUR","DURATION")]),
        ("{TYP} holiday in {LOC} {DAT}",                [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("DAT","DATE")]),
        ("pure {TYP} vibes, {LOC}, {BUD}",              [("TYP","TRAVEL_TYPE"),("LOC","LOCATION"),("BUD","BUDGET")]),
    ],
    "BUDGET": [
        ("my budget is {BUD}",                          [("BUD","BUDGET")]),
        ("I have {BUD} for a trip",                     [("BUD","BUDGET")]),
        ("trip to {LOC} under {BUD}",                   [("LOC","LOCATION"),("BUD","BUDGET")]),
        ("best trip with {BUD}",                        [("BUD","BUDGET")]),
        ("can I visit {LOC} with {BUD}?",               [("LOC","LOCATION"),("BUD","BUDGET")]),
        ("{DUR} trip anywhere on {BUD}",                [("DUR","DURATION"),("BUD","BUDGET")]),
        ("strict budget of {BUD} for {GRP}",            [("BUD","BUDGET"),("GRP","GROUP_SIZE")]),
        ("capped at {BUD} for {DUR} in {LOC}",         [("BUD","BUDGET"),("DUR","DURATION"),("LOC","LOCATION")]),
        ("affordable {TYP} trip under {BUD}",           [("TYP","TRAVEL_TYPE"),("BUD","BUDGET")]),
        ("{BUD} budget, {TYP} preferred, {DUR}",        [("BUD","BUDGET"),("TYP","TRAVEL_TYPE"),("DUR","DURATION")]),
    ],
    "DURATION": [
        ("I have {DUR} to travel",                      [("DUR","DURATION")]),
        ("{DUR} trip to {LOC}",                         [("DUR","DURATION"),("LOC","LOCATION")]),
        ("planning a {DUR} getaway",                    [("DUR","DURATION")]),
        ("only {DUR} available",                        [("DUR","DURATION")]),
        ("{DUR} {TYP} holiday in {LOC}",               [("DUR","DURATION"),("TYP","TRAVEL_TYPE"),("LOC","LOCATION")]),
        ("{DUR} budget trip to {LOC} under {BUD}",     [("DUR","DURATION"),("LOC","LOCATION"),("BUD","BUDGET")]),
        ("spending {DUR} in {LOC} with {GRP}",         [("DUR","DURATION"),("LOC","LOCATION"),("GRP","GROUP_SIZE")]),
        ("exactly {DUR} for {ACT} in {LOC}",           [("DUR","DURATION"),("ACT","ACTIVITY"),("LOC","LOCATION")]),
        ("{DUR} trip {DAT} to {LOC}",                  [("DUR","DURATION"),("DAT","DATE"),("LOC","LOCATION")]),
        ("maximum {DUR} trip for {GRP}",               [("DUR","DURATION"),("GRP","GROUP_SIZE")]),
    ],
}


# ---------------------------------------------------------------------------
# 3. BALANCE BOOSTER
# ---------------------------------------------------------------------------

def get_underrepresented_types(
    samples:       List[Dict],
    threshold_pct: float = CFG.BALANCE_BOOST_THRESHOLD,
) -> List[str]:
    """
    Return entity types present in fewer than threshold_pct% of samples.
    """
    from collections import Counter
    presence: Counter = Counter()
    for s in samples:
        seen: set = set()
        for tag in s["ner_tags"]:
            if tag.startswith("B-"):
                seen.add(tag[2:])
        for etype in seen:
            presence[etype] += 1

    n = len(samples)
    under = [
        etype for etype in ENTITY_TYPES
        if (presence.get(etype, 0) / n * 100) < threshold_pct
    ]
    return under


def generate_targeted_batch(
    entity_type: str,
    n:           int,
    domain:      Optional[str] = None,
) -> List[Dict]:
    """
    Generate n samples guaranteed to contain entity_type.
    Uses TARGETED_TEMPLATES exclusively.
    """
    from core.generator import SLOT_RESOLVERS, _DOMAIN_SLOTS
    from core.bio_labeler import LABEL2ID

    templates = TARGETED_TEMPLATES.get(entity_type, [])
    if not templates:
        return []

    samples:  List[Dict] = []
    attempts: int        = 0

    while len(samples) < n and attempts < n * 10:
        attempts += 1
        template_str, slot_schema = random.choice(templates)

        resolved: Dict[str, str] = {}
        for slot_key, _ in slot_schema:
            if slot_key in resolved:
                continue
            resolver = SLOT_RESOLVERS.get(slot_key)
            if not resolver:
                continue
            resolved[slot_key] = (
                resolver(domain=domain) if slot_key in _DOMAIN_SLOTS else resolver()
            )

        sentence = template_str
        for k, v in resolved.items():
            sentence = sentence.replace("{" + k + "}", v, 1)

        if re.search(r"\{[A-Z0-9]+\}", sentence):
            continue

        spans: List[Tuple[int, int, str]] = []
        cursor = 0
        ok = True
        for slot_key, etype in slot_schema:
            ent_text = resolved.get(slot_key)
            if not ent_text:
                continue
            try:
                start, end = find_entity_span(sentence, ent_text, cursor)
                spans.append((start, end, etype))
                cursor = end
            except ValueError:
                ok = False
                break

        if not ok:
            continue

        try:
            tokens, labels = bio_label(sentence, spans)
        except ValueError:
            continue

        s = format_sample(tokens, labels)
        s["meta"] = {
            "domain":     domain or "targeted",
            "complexity": "medium",
            "template":   template_str,
        }
        samples.append(s)

    return samples
