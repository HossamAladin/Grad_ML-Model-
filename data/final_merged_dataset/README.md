# AI Travel Planner -- NER Dataset

## Overview

Synthetic NER dataset for travel-domain named entity recognition.
Generated with template families, slot resolvers, domain-biased
vocabulary banks, and deterministic BIO annotation.

Designed to fine-tune **XLM-RoBERTa** for travel-request entity extraction.

## Statistics

| Split      | Samples |
|------------|---------|
| Train      | 15306 |
| Validation | 1886 |
| Test       | 1973 |
| **Total**  | **19165** |

## Entity Types

| Entity Type  | B- tokens in train |
|--------------|-------------------|
| LOCATION      |              17897 |
| DATE          |               4632 |
| DURATION      |               5765 |
| BUDGET        |               4410 |
| GROUP_SIZE    |               2839 |
| TRAVEL_TYPE   |               3935 |
| ACTIVITY      |               2316 |

## Label Schema

BIO format: `B-TYPE`, `I-TYPE`, `O`

```
O            -> outside any entity
B-LOCATION   -> first token of a location entity
I-LOCATION   -> continuation token of a location entity
(same pattern for all 7 entity types)
```

## Entity Types

LOCATION | DATE | DURATION | BUDGET | GROUP_SIZE | TRAVEL_TYPE | ACTIVITY

## Usage

```python
from datasets import load_from_disk
ds = load_from_disk('datasets/ner_dataset/hf_dataset')
train_ds = ds['train']
```

## XLM-RoBERTa Alignment

Use `core.xlm_preprocessor.align_labels_with_tokens()` to convert
whitespace-token BIO labels to subword-token labels with -100 masking
before passing to the HuggingFace Trainer.