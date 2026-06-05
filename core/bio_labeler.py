"""
=============================================================================
BIO ANNOTATION ENGINE  (production-stabilised)
=============================================================================

FIXES vs previous version
--------------------------
CR3 — Punctuation-attached token matching:
    Old condition:  ts >= span_start AND te <= span_end
        Fails for "Rome," because te=13 > span_end=12.
    New condition:  ts >= span_start AND ts < span_end
        Token is "in" the span if it STARTS within the span boundary.
        Trailing punctuation glued to a token no longer prevents matching.

Span search — whole-word guard:
    find_entity_span now verifies that the found index is not a partial
    match inside a longer word (e.g. "art" inside "start").  Falls back to
    a regex \b search when needed.

Design principles (unchanged):
    1. Deterministic: given sentence + spans → always valid output.
    2. Token-aligned: whitespace-split tokens 1-to-1 with labels.
    3. Multi-word: "New York", "5 days", "1500 dollars" handled correctly.
    4. Transition-safe: I- never emitted without preceding B- of same type.
    5. Conflict-free: overlapping spans raise ValueError.
=============================================================================
"""

import re
from typing import List, Tuple, Dict

# ---------------------------------------------------------------------------
# LABEL DEFINITIONS  (single authoritative source for the whole package)
# ---------------------------------------------------------------------------

ENTITY_TYPES: List[str] = [
    "LOCATION", "DATE", "DURATION", "BUDGET",
    "GROUP_SIZE", "TRAVEL_TYPE", "ACTIVITY",
]

ALLOWED_LABELS = {"O"} | {
    f"{prefix}-{etype}"
    for prefix in ("B", "I")
    for etype in ENTITY_TYPES
}

LABEL2ID: Dict[str, int] = {"O": 0}
_idx = 1
for _etype in ENTITY_TYPES:
    LABEL2ID[f"B-{_etype}"] = _idx;  _idx += 1
    LABEL2ID[f"I-{_etype}"] = _idx;  _idx += 1

ID2LABEL: Dict[int, str] = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS: int = len(LABEL2ID)  # 15  (O + 2 × 7)


# ---------------------------------------------------------------------------
# TOKENIZER  (whitespace-based, punctuation kept attached to host token)
# ---------------------------------------------------------------------------

def tokenize(sentence: str) -> List[str]:
    return sentence.split()


def get_token_char_spans(sentence: str, tokens: List[str]) -> List[Tuple[int, int]]:
    """
    Compute (start_char, end_char) for every token via sequential scan.
    Handles repeated tokens correctly.
    """
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for tok in tokens:
        start = sentence.index(tok, cursor)
        end   = start + len(tok)
        spans.append((start, end))
        cursor = end
    return spans


# ---------------------------------------------------------------------------
# CORE BIO LABELER
# ---------------------------------------------------------------------------

def bio_label(
    sentence: str,
    entity_spans: List[Tuple[int, int, str]],
) -> Tuple[List[str], List[str]]:
    """
    Args:
        sentence:      Raw sentence string.
        entity_spans:  [(start_char, end_char, entity_type), ...]
                       Spans must NOT overlap.

    Returns:
        tokens, labels  — parallel lists.

    Raises:
        ValueError on overlapping spans, unknown entity type,
        unmatched span, or invalid BIO transition.
    """
    tokens    = tokenize(sentence)
    tok_spans = get_token_char_spans(sentence, tokens)
    labels    = ["O"] * len(tokens)

    sorted_spans = sorted(entity_spans, key=lambda s: s[0])

    # Overlap check
    for i in range(len(sorted_spans) - 1):
        if sorted_spans[i][1] > sorted_spans[i + 1][0]:
            raise ValueError(
                f"Overlapping entity spans: {sorted_spans[i]} vs {sorted_spans[i+1]}"
            )

    for span_start, span_end, etype in sorted_spans:
        if etype not in ENTITY_TYPES:
            raise ValueError(f"Unknown entity type: '{etype}'")

        matched     = False
        first_in_span = True

        for tok_idx, (ts, te) in enumerate(tok_spans):
            # FIX CR3: use ts < span_end instead of te <= span_end.
            # A token is "inside" the entity span if its START character
            # falls within [span_start, span_end).  Trailing punctuation
            # glued to the token (e.g. "Rome,") does not block matching.
            if ts >= span_start and ts < span_end:
                if first_in_span:
                    labels[tok_idx] = f"B-{etype}"
                    first_in_span   = False
                else:
                    labels[tok_idx] = f"I-{etype}"
                matched = True
            elif ts >= span_end:
                break

        if not matched:
            raise ValueError(
                f"Entity span ({span_start},{span_end},'{etype}') matched no tokens "
                f"in: '{sentence}'"
            )

    validate_bio_sequence(tokens, labels)
    return tokens, labels


# ---------------------------------------------------------------------------
# BIO SEQUENCE VALIDATOR
# ---------------------------------------------------------------------------

def validate_bio_sequence(tokens: List[str], labels: List[str]) -> None:
    """Raises ValueError on any BIO rule violation."""
    if len(tokens) != len(labels):
        raise ValueError(
            f"Token/label length mismatch: {len(tokens)} tokens, {len(labels)} labels"
        )

    prev_label = "O"
    for i, (tok, lab) in enumerate(zip(tokens, labels)):
        if lab not in ALLOWED_LABELS:
            raise ValueError(f"Invalid label '{lab}' at pos {i} (token='{tok}')")

        if lab.startswith("I-"):
            etype = lab[2:]
            if prev_label not in (f"B-{etype}", f"I-{etype}"):
                raise ValueError(
                    f"Illegal I- transition at pos {i}: '{prev_label}' → '{lab}' "
                    f"(token='{tok}')"
                )
        prev_label = lab


# ---------------------------------------------------------------------------
# SPAN BUILDER  — entity text → character span in sentence
# ---------------------------------------------------------------------------

def find_entity_span(
    sentence: str,
    entity_text: str,
    start_search: int = 0,
) -> Tuple[int, int]:
    """
    Finds (start_char, end_char) of entity_text in sentence.

    Search order:
        1. Case-sensitive exact substring match.
        2. Case-insensitive substring match.
        3. Raises ValueError if not found.

    Whole-word guard:
        After locating the substring, verify the match is not embedded
        inside a longer alphanumeric word (e.g. 'art' inside 'start').
        If the candidate is a partial match, continue scanning.
    """
    def _is_word_boundary(s: str, start: int, end: int) -> bool:
        """True when the match at [start:end] is not a partial word."""
        before = s[start - 1] if start > 0 else " "
        after  = s[end]       if end < len(s) else " "
        return not (before.isalnum() or before == "_") and \
               not (after.isalnum()  or after  == "_")

    def _scan(haystack: str, needle: str, from_pos: int) -> int:
        """Return index of first word-boundary match, or -1."""
        pos = from_pos
        while True:
            idx = haystack.find(needle, pos)
            if idx == -1:
                return -1
            if _is_word_boundary(haystack, idx, idx + len(needle)):
                return idx
            pos = idx + 1  # move past partial match and keep scanning

    # 1. Case-sensitive
    idx = _scan(sentence, entity_text, start_search)

    # 2. Case-insensitive
    if idx == -1:
        lower_sent = sentence.lower()
        lower_ent  = entity_text.lower()
        idx = _scan(lower_sent, lower_ent, start_search)

    if idx == -1:
        raise ValueError(
            f"Entity '{entity_text}' not found (with word boundary) in: '{sentence}'"
        )

    return idx, idx + len(entity_text)


# ---------------------------------------------------------------------------
# SAMPLE FORMATTER  (HuggingFace-compatible)
# ---------------------------------------------------------------------------

def format_sample(tokens: List[str], labels: List[str]) -> Dict:
    return {
        "tokens":    tokens,
        "ner_tags":  labels,
        "label_ids": [LABEL2ID[l] for l in labels],
    }


# ---------------------------------------------------------------------------
# SELF-TEST
# ---------------------------------------------------------------------------

def _run_self_tests() -> None:
    cases = [
        (
            "Plan a romantic 5 day trip to Paris",
            [(7, 15, "TRAVEL_TYPE"), (16, 21, "DURATION"), (29, 34, "LOCATION")],
            ["O", "O", "B-TRAVEL_TYPE", "B-DURATION", "I-DURATION", "O", "O", "B-LOCATION"],
        ),
        (
            "I want a 5 day trip to Paris with 1000 dollars",
            [(9, 14, "DURATION"), (22, 27, "LOCATION"), (33, 44, "BUDGET")],
            ["O","O","O","B-DURATION","I-DURATION","O","O","B-LOCATION","O","B-BUDGET","I-BUDGET"],
        ),
        (
            "trip to New York for 2 people",
            [(8, 16, "LOCATION"), (21, 29, "GROUP_SIZE")],
            ["O","O","B-LOCATION","I-LOCATION","O","B-GROUP_SIZE","I-GROUP_SIZE"],
        ),
        # CR3 test: punctuation attached to entity token
        (
            "I love Paris, it has great museums",
            [(7, 12, "LOCATION"), (26, 33, "ACTIVITY")],
            ["O","O","B-LOCATION","O","O","O","B-ACTIVITY"],
        ),
    ]

    print("Running BIO self-tests...")
    for i, (sent, spans, expected) in enumerate(cases):
        tokens, labels = bio_label(sent, spans)
        assert labels == expected, (
            f"Test {i+1} FAILED\n"
            f"  sent:     {sent}\n"
            f"  tokens:   {tokens}\n"
            f"  got:      {labels}\n"
            f"  expected: {expected}"
        )
        print(f"  Test {i+1} PASSED: {list(zip(tokens, labels))}")

    # Word-boundary guard test
    idx, end = find_entity_span("I want art galleries in art", "art", 0)
    assert idx == 7, f"Expected 7, got {idx}"
    idx2, _ = find_entity_span("I want art galleries in art", "art", end)
    assert idx2 == 24, f"Expected 24, got {idx2}"
    print("  Word-boundary test PASSED")

    print("All BIO self-tests passed.\n")


if __name__ == "__main__":
    _run_self_tests()
