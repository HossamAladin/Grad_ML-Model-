"""
=============================================================================
XLM-ROBERTA PREPROCESSING  --  word_ids() subword alignment
=============================================================================

Problem being solved
--------------------
Our NER dataset uses WHITESPACE tokens aligned 1-to-1 with BIO labels.
XLM-RoBERTa uses a sentencepiece SUBWORD tokeniser: a single whitespace
token such as "New" may become ["▁New"] or "York" may split into
["▁York"] if it's a common word, but "Patagonia" could become
["▁Pat", "ago", "nia"] -- three subtokens for one whitespace token.

We must map one whitespace-token label -> multiple subtoken positions:
    - First subtoken of word  -> inherits the original label
    - Subsequent subtokens    -> get -100  (masked; ignored by the loss)
    - Special tokens          -> get -100  ([CLS], [SEP], [PAD])

This is the standard approach described in HuggingFace NER tutorials
and is required for XLM-RoBERTa token classification fine-tuning.

Design choices
--------------
- Only the FIRST subtoken of each word receives the BIO label.
  Using I- labels for non-first subtokens is an alternative but -100
  is more common and avoids inflating entity token counts artificially.
- Padding is applied to max_length using the tokeniser's pad token.
- Truncation is enabled; sentences > max_length whitespace tokens are
  rare in our dataset (templates produce short sentences) but handled.

Classes / functions
-------------------
align_labels_with_tokens(tokenizer, tokens, labels, label2id, max_length)
    Low-level function.  Takes one sample; returns tokenizer output +
    aligned "labels" list (integers with -100 where appropriate).

DatasetPreprocessor
    Wraps a HuggingFace Dataset or list of samples and applies the
    alignment in batch, returning a dataset ready for Trainer.
=============================================================================
"""

from typing import List, Dict, Optional, Union

from core.bio_labeler import LABEL2ID, ID2LABEL, NUM_LABELS

# Sentinel for ignored positions (PyTorch CrossEntropyLoss default)
IGNORE_LABEL: int = -100

# Default max sequence length for XLM-RoBERTa-base
DEFAULT_MAX_LENGTH: int = 128


# ---------------------------------------------------------------------------
# LOW-LEVEL ALIGNMENT FUNCTION
# ---------------------------------------------------------------------------

def align_labels_with_tokens(
    tokenizer,
    tokens:     List[str],
    labels:     List[str],
    label2id:   Dict[str, int] = LABEL2ID,
    max_length: int            = DEFAULT_MAX_LENGTH,
) -> Dict:
    """
    Tokenise a pre-split word sequence and align its BIO label sequence
    to the resulting subword tokens.

    Args:
        tokenizer:  A HuggingFace fast tokenizer (e.g. XLMRobertaTokenizerFast).
                    Must support `.word_ids()` -- requires a FAST tokenizer.
        tokens:     List of whitespace tokens, e.g. ["Plan", "a", "5", "day", ...].
        labels:     Parallel BIO label list,   e.g. ["O", "O", "B-DURATION", ...].
        label2id:   Mapping from label string to integer ID.
        max_length: Maximum total subword sequence length (including special tokens).

    Returns:
        Dict with keys:
            input_ids       : List[int]
            attention_mask  : List[int]
            labels          : List[int]   (-100 for special/non-first subtokens)

        (Other tokenizer fields such as token_type_ids may also be present.)
    """
    assert len(tokens) == len(labels), (
        f"Token/label length mismatch: {len(tokens)} tokens, {len(labels)} labels"
    )

    tokenized = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,          # return plain Python lists
    )

    word_ids = tokenized.word_ids()   # None for special tokens, int for words

    aligned: List[int] = []
    prev_word_id: Optional[int] = None

    for word_id in word_ids:
        if word_id is None:
            # Special token ([CLS], [SEP], [PAD])
            aligned.append(IGNORE_LABEL)
        elif word_id != prev_word_id:
            # First subtoken of a new word -> assign real label
            label_str = labels[word_id] if word_id < len(labels) else "O"
            aligned.append(label2id.get(label_str, label2id["O"]))
        else:
            # Continuation subtoken -> ignored by loss
            aligned.append(IGNORE_LABEL)
        prev_word_id = word_id

    tokenized["labels"] = aligned
    return dict(tokenized)


# ---------------------------------------------------------------------------
# BATCH PREPROCESSOR
# ---------------------------------------------------------------------------

class DatasetPreprocessor:
    """
    Applies XLM-RoBERTa subword alignment to an entire dataset.

    Usage
    -----
    from transformers import AutoTokenizer
    from datasets import load_from_disk

    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    ds = load_from_disk("datasets/ner_dataset/hf_dataset")

    preprocessor = DatasetPreprocessor(tokenizer, max_length=128)
    tokenized_ds = preprocessor.process_dataset_dict(ds)

    # tokenized_ds is a DatasetDict ready for Trainer
    """

    def __init__(
        self,
        tokenizer,
        max_length: int = DEFAULT_MAX_LENGTH,
        label2id:   Dict[str, int] = LABEL2ID,
    ):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.label2id   = label2id

    # ------------------------------------------------------------------
    # Process a HuggingFace DatasetDict
    # ------------------------------------------------------------------

    def process_dataset_dict(self, dataset_dict) -> "DatasetDict":
        """
        Args:
            dataset_dict: HuggingFace DatasetDict with splits
                          each containing "tokens" and "ner_tags" columns.
        Returns:
            DatasetDict with input_ids, attention_mask, labels columns.
        """
        return dataset_dict.map(
            self._tokenize_and_align,
            batched=True,
            remove_columns=dataset_dict["train"].column_names,
        )

    # ------------------------------------------------------------------
    # Process a single split (HuggingFace Dataset)
    # ------------------------------------------------------------------

    def process_split(self, dataset) -> "Dataset":
        return dataset.map(
            self._tokenize_and_align,
            batched=True,
            remove_columns=dataset.column_names,
        )

    # ------------------------------------------------------------------
    # Process a plain list of sample dicts
    # ------------------------------------------------------------------

    def process_samples(self, samples: List[Dict]) -> List[Dict]:
        """
        Process a list of sample dicts (as produced by the generator).
        Returns a list of dicts with input_ids, attention_mask, labels.
        """
        return [
            align_labels_with_tokens(
                self.tokenizer,
                s["tokens"],
                s["ner_tags"],
                self.label2id,
                self.max_length,
            )
            for s in samples
        ]

    # ------------------------------------------------------------------
    # Internal batch function for HuggingFace .map()
    # ------------------------------------------------------------------

    def _tokenize_and_align(self, batch: Dict) -> Dict:
        """
        Batch tokenization function for HuggingFace Dataset.map().
        Expects batch["tokens"]   = List[List[str]]
               batch["ner_tags"]  = List[List[str]]
        """
        tokenized = self.tokenizer(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors=None,
        )

        all_labels: List[List[int]] = []

        for i, word_ids in enumerate(tokenized.word_ids(batch_index=i) for i in range(len(batch["tokens"]))):
            raw_labels = batch["ner_tags"][i]
            aligned: List[int] = []
            prev_wid: Optional[int] = None

            for word_id in word_ids:
                if word_id is None:
                    aligned.append(IGNORE_LABEL)
                elif word_id != prev_wid:
                    label_str = raw_labels[word_id] if word_id < len(raw_labels) else "O"
                    aligned.append(self.label2id.get(label_str, self.label2id["O"]))
                else:
                    aligned.append(IGNORE_LABEL)
                prev_wid = word_id

            all_labels.append(aligned)

        tokenized["labels"] = all_labels
        return dict(tokenized)


# ---------------------------------------------------------------------------
# UTILITY: verify alignment on a single sample (for debugging)
# ---------------------------------------------------------------------------

def debug_alignment(tokenizer, sample: Dict, max_length: int = DEFAULT_MAX_LENGTH) -> None:
    """
    Print a table showing token -> subtokens -> aligned label for inspection.
    """
    result   = align_labels_with_tokens(
        tokenizer, sample["tokens"], sample["ner_tags"],
        max_length=max_length,
    )
    word_ids = tokenizer(
        sample["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
    ).word_ids()

    subword_tokens = tokenizer.convert_ids_to_tokens(result["input_ids"])

    print(f"{'Subword':<20} {'Word-ID':>7}  {'Label-ID':>8}  {'Label':>15}")
    print("-" * 55)
    for tok, wid, lid in zip(subword_tokens, word_ids, result["labels"]):
        label_str = ID2LABEL.get(lid, "IGNORED") if lid != IGNORE_LABEL else "-100"
        word_tok  = sample["tokens"][wid] if wid is not None else "[SPECIAL]"
        print(f"{tok:<20} {str(wid):>7}  {lid:>8}  {label_str:>15}  ({word_tok})")
