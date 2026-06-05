"""
=============================================================================
VALIDATOR: Dataset Quality Gate  (extended)
=============================================================================

New in this version
-------------------
- Near-duplicate detection via n-gram Jaccard similarity.
  Samples whose sentence Jaccard similarity exceeds CFG.NEAR_DUP_JACCARD_THRESHOLD
  are collapsed to the first occurrence.

- Stratified train / validation / test split.
  Samples are grouped by entity-type presence fingerprint so that each
  split receives a proportional share of every entity-type combination.

Existing checks retained
------------------------
1. Label sequence validation (wraps bio_labeler.validate_bio_sequence).
2. Exact deduplication on lowercased sentence string.
3. Entity distribution audit.
4. Token-length statistics.
5. Domain / complexity meta distribution.
6. Balance warnings (coverage % and max/min ratio).
=============================================================================
"""

import random
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, FrozenSet

from core.bio_labeler import validate_bio_sequence, ENTITY_TYPES, LABEL2ID
from core.config import CFG


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _sentence_key(sample: Dict) -> str:
    return " ".join(sample["tokens"]).lower().strip()


def _ngram_set(text: str, n: int = CFG.NEAR_DUP_NGRAM_SIZE) -> FrozenSet[str]:
    words = text.split()
    if len(words) < n:
        return frozenset(words)
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def _jaccard(a: FrozenSet, b: FrozenSet) -> float:
    if not a and not b:
        return 1.0
    intersection = len(a & b)
    union        = len(a | b)
    return intersection / union if union else 0.0


def _entity_fingerprint(sample: Dict) -> FrozenSet[str]:
    """Frozenset of entity types present in a sample (used for stratified split)."""
    return frozenset(
        tag[2:] for tag in sample["ner_tags"] if tag.startswith("B-")
    )


# ---------------------------------------------------------------------------
# MAIN VALIDATOR
# ---------------------------------------------------------------------------

class DatasetValidator:
    """Full quality gate for a generated NER dataset."""

    def __init__(self, samples: List[Dict]):
        self.samples = samples
        self.deduplicated_samples: List[Dict] = []
        self.report: Dict = {}

    # ------------------------------------------------------------------
    # PUBLIC ENTRY POINT
    # ------------------------------------------------------------------

    def run(self, verbose: bool = True) -> Dict:
        n = len(self.samples)
        if n == 0:
            raise ValueError("Empty sample list passed to validator.")

        # 1. Label sequence validation -- drop malformed samples
        invalid_count = self._validate_label_sequences()

        # 2. Exact deduplication
        after_exact = self._exact_deduplicate(self.samples)

        # 3. Near-duplicate detection
        unique_samples = self._near_dedup(after_exact)

        # 4. Entity distribution
        entity_counts, entity_presence = self._entity_distribution(unique_samples)

        # 5. Token-length stats
        length_stats = self._length_stats(unique_samples)

        # 6. Meta distribution
        meta_stats = self._meta_distribution(unique_samples)

        # 7. Balance warnings
        balance_warnings = self._balance_check(entity_presence, len(unique_samples))

        self.deduplicated_samples = unique_samples

        n_after_invalid = n - invalid_count
        self.report = {
            "total_input_samples":         n,
            "invalid_samples_dropped":     invalid_count,
            "exact_duplicates_dropped":    n_after_invalid - len(after_exact),
            "near_duplicates_dropped":     len(after_exact) - len(unique_samples),
            "final_sample_count":          len(unique_samples),
            "entity_token_counts":         dict(entity_counts),
            "entity_presence_pct": {
                k: round(v / len(unique_samples) * 100, 2)
                for k, v in entity_presence.items()
            },
            "length_stats":    length_stats,
            "meta_stats":      meta_stats,
            "balance_warnings": balance_warnings,
        }

        if verbose:
            self._print_report()

        return self.report

    # ------------------------------------------------------------------
    # STRATIFIED SPLIT
    # ------------------------------------------------------------------

    def stratified_split(
        self,
        train_ratio: float = CFG.TRAIN_RATIO,
        val_ratio:   float = CFG.VAL_RATIO,
        seed:        int   = CFG.SEED,
    ) -> Dict[str, List[Dict]]:
        """
        Split deduplicated_samples into train / validation / test while
        preserving the entity-type distribution across splits.

        Samples are grouped by their entity-fingerprint (which entity types
        are present).  Each group is independently shuffled and split at the
        same ratios, then merged.

        Returns {"train": [...], "validation": [...], "test": [...]}.
        """
        if not self.deduplicated_samples:
            raise RuntimeError("Run .run() before calling stratified_split().")

        rng = random.Random(seed)

        # Group by fingerprint
        groups: Dict[FrozenSet, List[Dict]] = defaultdict(list)
        for s in self.deduplicated_samples:
            groups[_entity_fingerprint(s)].append(s)

        train, val, test = [], [], []

        for fp, bucket in groups.items():
            rng.shuffle(bucket)
            n    = len(bucket)
            n_tr = max(1, int(n * train_ratio))
            n_va = max(1, int(n * val_ratio))

            train.extend(bucket[:n_tr])
            val.extend(bucket[n_tr:n_tr + n_va])
            test.extend(bucket[n_tr + n_va:])

        rng.shuffle(train)
        rng.shuffle(val)
        rng.shuffle(test)

        return {"train": train, "validation": val, "test": test}

    # ------------------------------------------------------------------
    # 1. LABEL SEQUENCE VALIDATION
    # ------------------------------------------------------------------

    def _validate_label_sequences(self) -> int:
        invalid = []
        for i, s in enumerate(self.samples):
            try:
                validate_bio_sequence(s["tokens"], s["ner_tags"])
            except ValueError:
                invalid.append(i)

        valid_set    = set(range(len(self.samples))) - set(invalid)
        self.samples = [self.samples[i] for i in sorted(valid_set)]
        return len(invalid)

    # ------------------------------------------------------------------
    # 2. EXACT DEDUPLICATION
    # ------------------------------------------------------------------

    @staticmethod
    def _exact_deduplicate(samples: List[Dict]) -> List[Dict]:
        seen: set = set()
        unique:  List[Dict] = []
        for s in samples:
            key = _sentence_key(s)
            if key not in seen:
                seen.add(key)
                unique.append(s)
        return unique

    # ------------------------------------------------------------------
    # 3. NEAR-DUPLICATE DETECTION  (Jaccard on n-gram shingles)
    # ------------------------------------------------------------------

    @staticmethod
    def _near_dedup(
        samples:   List[Dict],
        threshold: float = CFG.NEAR_DUP_JACCARD_THRESHOLD,
        ngram_n:   int   = CFG.NEAR_DUP_NGRAM_SIZE,
    ) -> List[Dict]:
        """
        Greedy near-dedup: keep the first occurrence of each near-duplicate
        cluster.  O(n2) -- acceptable for n <= 15 000 samples.
        """
        kept:     List[Dict]          = []
        shingles: List[FrozenSet[str]] = []

        for s in samples:
            key = _sentence_key(s)
            sh  = _ngram_set(key, ngram_n)
            is_near_dup = any(_jaccard(sh, prev) >= threshold for prev in shingles)
            if not is_near_dup:
                kept.append(s)
                shingles.append(sh)

        return kept

    # ------------------------------------------------------------------
    # 4. ENTITY DISTRIBUTION
    # ------------------------------------------------------------------

    @staticmethod
    def _entity_distribution(
        samples: List[Dict],
    ) -> Tuple[Counter, Counter]:
        token_counts:    Counter = Counter()
        presence_counts: Counter = Counter()

        for s in samples:
            seen: set = set()
            for tag in s["ner_tags"]:
                if tag.startswith("B-"):
                    etype = tag[2:]
                    token_counts[etype]  += 1
                    seen.add(etype)
            for etype in seen:
                presence_counts[etype] += 1

        return token_counts, presence_counts

    # ------------------------------------------------------------------
    # 5. TOKEN LENGTH STATS
    # ------------------------------------------------------------------

    @staticmethod
    def _length_stats(samples: List[Dict]) -> Dict:
        lengths = sorted(len(s["tokens"]) for s in samples)
        if not lengths:
            return {}
        n = len(lengths)
        return {
            "min":    lengths[0],
            "max":    lengths[-1],
            "mean":   round(sum(lengths) / n, 2),
            "median": lengths[n // 2],
            "p5":     lengths[max(0, n * 5 // 100)],
            "p95":    lengths[min(n - 1, n * 95 // 100)],
        }

    # ------------------------------------------------------------------
    # 6. META DISTRIBUTION
    # ------------------------------------------------------------------

    @staticmethod
    def _meta_distribution(samples: List[Dict]) -> Dict:
        domain_counts:     Counter = Counter()
        complexity_counts: Counter = Counter()
        for s in samples:
            meta = s.get("meta", {})
            domain_counts[meta.get("domain", "unknown")]         += 1
            complexity_counts[meta.get("complexity", "unknown")] += 1
        return {
            "domains":      dict(domain_counts.most_common()),
            "complexities": dict(complexity_counts.most_common()),
        }

    # ------------------------------------------------------------------
    # 7. BALANCE WARNINGS
    # ------------------------------------------------------------------

    @staticmethod
    def _balance_check(presence: Counter, n: int) -> List[str]:
        if n == 0:
            return []
        warnings: List[str] = []
        pcts = {etype: presence.get(etype, 0) / n * 100 for etype in ENTITY_TYPES}

        for etype, pct in pcts.items():
            if pct < CFG.MIN_ENTITY_COVERAGE_PCT:
                warnings.append(
                    f"LOW COVERAGE: {etype} in {pct:.1f}% of samples "
                    f"(min {CFG.MIN_ENTITY_COVERAGE_PCT}%)"
                )

        non_zero = [v for v in pcts.values() if v > 0]
        if non_zero and (max(non_zero) / min(non_zero)) > CFG.TARGET_ENTITY_BALANCE_RATIO:
            maxe = max(pcts, key=pcts.get)
            mine = min(pcts, key=pcts.get)
            ratio = pcts[maxe] / (pcts[mine] or 1e-9)
            warnings.append(
                f"IMBALANCE: {maxe} ({pcts[maxe]:.1f}%) vs "
                f"{mine} ({pcts[mine]:.1f}%) - ratio {ratio:.1f}x "
                f"(target < {CFG.TARGET_ENTITY_BALANCE_RATIO}x)"
            )

        return warnings

    # ------------------------------------------------------------------
    # PRETTY PRINT
    # ------------------------------------------------------------------

    def _print_report(self) -> None:
        r = self.report
        print("\n" + "=" * 62)
        print("  DATASET VALIDATION REPORT")
        print("=" * 62)
        print(f"  Input samples          : {r['total_input_samples']:>7}")
        print(f"  Invalid dropped        : {r['invalid_samples_dropped']:>7}")
        print(f"  Exact dupes dropped    : {r['exact_duplicates_dropped']:>7}")
        print(f"  Near-dupes dropped     : {r['near_duplicates_dropped']:>7}")
        print(f"  Final samples          : {r['final_sample_count']:>7}")
        print()
        print("  Entity Presence (% of samples):")
        for etype in ENTITY_TYPES:
            pct = r["entity_presence_pct"].get(etype, 0.0)
            bar = "#" * int(pct / 2)
            print(f"    {etype:<15} {pct:>6.1f}%  {bar}")
        print()
        ls = r["length_stats"]
        print(f"  Token lengths: min={ls.get('min')}  max={ls.get('max')}  "
              f"mean={ls.get('mean')}  median={ls.get('median')}  "
              f"p5={ls.get('p5')}  p95={ls.get('p95')}")
        print()
        print("  Complexity Distribution:")
        for k, v in r["meta_stats"]["complexities"].items():
            pct = v / r["final_sample_count"] * 100 if r["final_sample_count"] else 0
            print(f"    {k:<12} {v:>6} ({pct:.1f}%)")
        print()
        if r["balance_warnings"]:
            print("  WARNINGS:")
            for w in r["balance_warnings"]:
                print(f"    >> {w}")
        else:
            print("  No balance warnings.")
        print("=" * 62 + "\n")
