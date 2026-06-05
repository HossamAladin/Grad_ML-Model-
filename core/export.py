"""
=============================================================================
EXPORT: HuggingFace-Compatible Dataset Export  (stabilised)
=============================================================================

FIXES vs previous version
--------------------------
- Stratified split: delegates to DatasetValidator.stratified_split()
  instead of a random shuffle, preserving entity-type distributions
  across train / validation / test.

- HuggingFace export field layout:
    ner_tags  -> Sequence(Value("string"))  string label names e.g. "B-LOCATION"
    label_ids -> Sequence(Value("int32"))   integer class IDs
  Previously ner_tags was declared as ClassLabel but populated with
  integer values -> schema mismatch.  Now both fields are exported
  explicitly so downstream code can use whichever representation it needs.

- DatasetExporter.export() accepts a pre-computed splits dict from
  DatasetValidator so the splitting logic is not duplicated.
=============================================================================
"""

import os
import json
import csv
from typing import List, Dict, Optional

from core.bio_labeler import LABEL2ID, ID2LABEL, ENTITY_TYPES
from core.config import CFG


# ---------------------------------------------------------------------------
# DATASET EXPORTER
# ---------------------------------------------------------------------------

class DatasetExporter:

    def __init__(
        self,
        output_dir: str = CFG.OUTPUT_DIR,
    ):
        self.output_dir = output_dir
        self.splits: Dict[str, List[Dict]] = {}

    # ------------------------------------------------------------------
    # PUBLIC ENTRY POINT
    # ------------------------------------------------------------------

    def export(
        self,
        splits:  Dict[str, List[Dict]],
        formats: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        Args:
            splits:  {"train": [...], "validation": [...], "test": [...]}
                     Produced by DatasetValidator.stratified_split().
            formats: subset of ["jsonl", "hf", "csv"]; defaults to all.

        Returns:
            dict of {format_name: output_path}.
        """
        if formats is None:
            formats = ["jsonl", "hf", "csv"]

        self.splits = splits
        os.makedirs(self.output_dir, exist_ok=True)

        total = sum(len(v) for v in splits.values())
        print(f"[Export] train={len(splits.get('train',[]))} | "
              f"val={len(splits.get('validation',[]))} | "
              f"test={len(splits.get('test',[]))} | total={total}")

        outputs: Dict[str, str] = {}

        if "jsonl" in formats:
            outputs["jsonl"] = self._export_jsonl()

        if "csv" in formats:
            outputs["csv"] = self._export_csv()

        if "hf" in formats:
            try:
                outputs["hf"] = self._export_hf()
            except ImportError:
                print("[Export] 'datasets' library not found -- skipping HF export. "
                      "Run: pip install datasets")

        outputs["label_map"]    = self._write_label_map()
        outputs["dataset_card"] = self._write_dataset_card()

        print(f"[Export] Done. Output: {self.output_dir}")
        return outputs

    # ------------------------------------------------------------------
    # JSONL
    # ------------------------------------------------------------------

    def _export_jsonl(self) -> str:
        base = os.path.join(self.output_dir, "jsonl")
        os.makedirs(base, exist_ok=True)
        for split_name, split_data in self.splits.items():
            path = os.path.join(base, f"{split_name}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for sample in split_data:
                    record = {
                        "tokens":    sample["tokens"],
                        "ner_tags":  sample["ner_tags"],
                        "label_ids": sample["label_ids"],
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[Export] JSONL -> {path} ({len(split_data)} samples)")
        return base

    # ------------------------------------------------------------------
    # CSV  (one row per token for easy inspection)
    # ------------------------------------------------------------------

    def _export_csv(self) -> str:
        base = os.path.join(self.output_dir, "csv")
        os.makedirs(base, exist_ok=True)
        for split_name, split_data in self.splits.items():
            path = os.path.join(base, f"{split_name}.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["sentence_id", "token_id", "token", "ner_tag", "label_id"])
                for sent_id, sample in enumerate(split_data):
                    for tok_id, (tok, tag, lid) in enumerate(
                        zip(sample["tokens"], sample["ner_tags"], sample["label_ids"])
                    ):
                        writer.writerow([sent_id, tok_id, tok, tag, lid])
            print(f"[Export] CSV -> {path}")
        return base

    # ------------------------------------------------------------------
    # HUGGINGFACE DATASETDICT
    # ------------------------------------------------------------------

    def _export_hf(self) -> str:
        from datasets import Dataset, DatasetDict, Sequence, Value, Features

        # FIX: ner_tags -> string labels, label_ids -> int32 IDs
        # Avoids the ClassLabel + integer mismatch from the previous version.
        features = Features({
            "tokens":    Sequence(Value("string")),
            "ner_tags":  Sequence(Value("string")),
            "label_ids": Sequence(Value("int32")),
        })

        def to_hf(split_data: List[Dict]) -> Dict:
            return {
                "tokens":    [s["tokens"]    for s in split_data],
                "ner_tags":  [s["ner_tags"]  for s in split_data],
                "label_ids": [s["label_ids"] for s in split_data],
            }

        ds_dict = DatasetDict({
            split_name: Dataset.from_dict(to_hf(split_data), features=features)
            for split_name, split_data in self.splits.items()
        })

        path = os.path.join(self.output_dir, "hf_dataset")
        ds_dict.save_to_disk(path)
        print(f"[Export] HuggingFace DatasetDict -> {path}")
        return path

    # ------------------------------------------------------------------
    # LABEL MAP
    # ------------------------------------------------------------------

    def _write_label_map(self) -> str:
        path = os.path.join(self.output_dir, "label_map.json")
        data = {
            "label2id":    LABEL2ID,
            "id2label":    {str(k): v for k, v in ID2LABEL.items()},
            "num_labels":  len(LABEL2ID),
            "entity_types": ENTITY_TYPES,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[Export] Label map -> {path}")
        return path

    # ------------------------------------------------------------------
    # DATASET CARD
    # ------------------------------------------------------------------

    def _write_dataset_card(self) -> str:
        path  = os.path.join(self.output_dir, "README.md")
        train = self.splits.get("train", [])
        val   = self.splits.get("validation", [])
        test  = self.splits.get("test", [])
        total = len(train) + len(val) + len(test)

        from collections import Counter
        ec: Counter = Counter()
        for s in train:
            for tag in s["ner_tags"]:
                if tag.startswith("B-"):
                    ec[tag[2:]] += 1

        lines = [
            "# AI Travel Planner -- NER Dataset",
            "",
            "## Overview",
            "",
            "Synthetic NER dataset for travel-domain named entity recognition.",
            "Generated with template families, slot resolvers, domain-biased",
            "vocabulary banks, and deterministic BIO annotation.",
            "",
            "Designed to fine-tune **XLM-RoBERTa** for travel-request entity extraction.",
            "",
            "## Statistics",
            "",
            f"| Split      | Samples |",
            f"|------------|---------|",
            f"| Train      | {len(train)} |",
            f"| Validation | {len(val)} |",
            f"| Test       | {len(test)} |",
            f"| **Total**  | **{total}** |",
            "",
            "## Entity Types",
            "",
            "| Entity Type  | B- tokens in train |",
            "|--------------|-------------------|",
        ]
        for etype in ENTITY_TYPES:
            lines.append(f"| {etype:<13} | {ec.get(etype, 0):>18} |")

        lines += [
            "",
            "## Label Schema",
            "",
            "BIO format: `B-TYPE`, `I-TYPE`, `O`",
            "",
            "```",
            "O            -> outside any entity",
            "B-LOCATION   -> first token of a location entity",
            "I-LOCATION   -> continuation token of a location entity",
            "(same pattern for all 7 entity types)",
            "```",
            "",
            "## Entity Types",
            "",
            "LOCATION | DATE | DURATION | BUDGET | GROUP_SIZE | TRAVEL_TYPE | ACTIVITY",
            "",
            "## Usage",
            "",
            "```python",
            "from datasets import load_from_disk",
            "ds = load_from_disk('datasets/ner_dataset/hf_dataset')",
            "train_ds = ds['train']",
            "```",
            "",
            "## XLM-RoBERTa Alignment",
            "",
            "Use `core.xlm_preprocessor.align_labels_with_tokens()` to convert",
            "whitespace-token BIO labels to subword-token labels with -100 masking",
            "before passing to the HuggingFace Trainer.",
        ]

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[Export] Dataset card -> {path}")
        return path
