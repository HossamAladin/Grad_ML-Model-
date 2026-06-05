"""
Post-pipeline report generator.
Reads the exported dataset and writes:
  - dataset_summary.json
  - validation_report.json
Run after run_pipeline.py completes.
"""

import json
import os
from collections import Counter
from typing import Dict, List

from core.bio_labeler import ENTITY_TYPES, validate_bio_sequence


def load_jsonl(path: str) -> List[Dict]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def entity_stats(samples: List[Dict]) -> Dict:
    token_counts   = Counter()
    presence_counts = Counter()
    for s in samples:
        seen = set()
        for tag in s["ner_tags"]:
            if tag.startswith("B-"):
                etype = tag[2:]
                token_counts[etype]  += 1
                seen.add(etype)
        for etype in seen:
            presence_counts[etype] += 1
    n = len(samples)
    return {
        "entity_token_counts": dict(token_counts),
        "entity_presence_counts": dict(presence_counts),
        "entity_presence_pct": {
            k: round(presence_counts.get(k, 0) / n * 100, 2)
            for k in ENTITY_TYPES
        },
    }


def validate_samples(samples: List[Dict]) -> Dict:
    invalid, empty, all_o = [], [], []
    for i, s in enumerate(samples):
        if not s.get("tokens"):
            empty.append(i)
            continue
        try:
            validate_bio_sequence(s["tokens"], s["ner_tags"])
        except ValueError as e:
            invalid.append({"index": i, "error": str(e)})
        if all(t == "O" for t in s["ner_tags"]):
            all_o.append(i)
    return {
        "invalid_bio_count": len(invalid),
        "empty_sample_count": len(empty),
        "all_O_sample_count": len(all_o),
        "invalid_examples": invalid[:5],
    }


def run(output_dir: str) -> None:
    jsonl_dir = os.path.join(output_dir, "jsonl")
    splits = {}
    for split in ("train", "validation", "test"):
        path = os.path.join(jsonl_dir, f"{split}.jsonl")
        if os.path.exists(path):
            splits[split] = load_jsonl(path)

    all_samples = [s for ss in splits.values() for s in ss]
    total = len(all_samples)

    # ---- dataset_summary.json ----------------------------------------
    summary = {
        "total_samples": total,
        "splits": {k: len(v) for k, v in splits.items()},
        "entity_stats": entity_stats(all_samples),
        "train_entity_stats": entity_stats(splits.get("train", [])),
        "token_length_stats": _length_stats(all_samples),
        "all_entity_types_present": all(
            Counter(
                tag[2:] for s in all_samples for tag in s["ner_tags"]
                if tag.startswith("B-")
            ).get(e, 0) > 0
            for e in ENTITY_TYPES
        ),
        "output_directory": output_dir,
        "label_map_path": os.path.join(output_dir, "label_map.json"),
        "hf_dataset_path": os.path.join(output_dir, "hf_dataset"),
    }

    summary_path = os.path.join(output_dir, "dataset_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Reports] dataset_summary.json -> {summary_path}")

    # ---- validation_report.json --------------------------------------
    val_results = {}
    for split, samples in splits.items():
        val_results[split] = validate_samples(samples)

    report = {
        "validation_status": "PASS" if all(
            v["invalid_bio_count"] == 0 and v["empty_sample_count"] == 0
            for v in val_results.values()
        ) else "FAIL",
        "per_split": val_results,
        "total_invalid_bio":    sum(v["invalid_bio_count"]  for v in val_results.values()),
        "total_empty_samples":  sum(v["empty_sample_count"] for v in val_results.values()),
        "total_all_O_samples":  sum(v["all_O_sample_count"] for v in val_results.values()),
    }

    report_path = os.path.join(output_dir, "validation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[Reports] validation_report.json -> {report_path}")

    # ---- Console summary ---------------------------------------------
    print()
    print("=" * 55)
    print("  FINAL DATASET REPORT")
    print("=" * 55)
    print(f"  Total samples     : {total:>7}")
    for sp, cnt in summary["splits"].items():
        print(f"  {sp:<18}: {cnt:>7}")
    print()
    print("  Entity presence (% of ALL samples):")
    for etype in ENTITY_TYPES:
        pct = summary["entity_stats"]["entity_presence_pct"].get(etype, 0)
        bar = "#" * int(pct / 2)
        print(f"    {etype:<15} {pct:>6.1f}%  {bar}")
    print()
    print(f"  All 7 entity types present: {summary['all_entity_types_present']}")
    print(f"  Validation status         : {report['validation_status']}")
    print(f"  Invalid BIO sequences     : {report['total_invalid_bio']}")
    print(f"  Empty samples             : {report['total_empty_samples']}")
    print("=" * 55)


def _length_stats(samples: List[Dict]) -> Dict:
    lengths = sorted(len(s["tokens"]) for s in samples)
    if not lengths:
        return {}
    n = len(lengths)
    return {
        "min": lengths[0], "max": lengths[-1],
        "mean": round(sum(lengths) / n, 2),
        "median": lengths[n // 2],
        "p5":  lengths[max(0, n * 5 // 100)],
        "p95": lengths[min(n - 1, n * 95 // 100)],
    }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/final_merged_dataset")
    args = p.parse_args()
    run(args.out)
