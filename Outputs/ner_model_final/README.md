---
language: en
tags:
  - token-classification
  - ner
  - travel
  - xlm-roberta
license: mit
---

# AI Travel Planner — NER Model

Named Entity Recognition model for the AI Travel Planner graduation project.
Fine-tuned from `xlm-roberta-base` on a custom synthetic + ATIS travel dataset.

## Labels

| ID | Label | ID | Label |
|----|-------|----|-------|
| 0 | O | 8 | B-GROUP_SIZE |
| 1 | B-LOCATION | 9 | I-GROUP_SIZE |
| 2 | I-LOCATION | 10 | B-TRAVEL_TYPE |
| 3 | B-DATE | 11 | I-TRAVEL_TYPE |
| 4 | I-DATE | 12 | B-ACTIVITY |
| 5 | B-DURATION | 13 | I-ACTIVITY |
| 6 | I-DURATION | | |
| 7 | B-BUDGET | | |
| 8 | I-BUDGET | | |

## Performance (Test Set)

| Metric    | Score  |
|-----------|--------|
| F1        | 0.9978 |
| Precision | 0.9972 |
| Recall    | 0.9983 |
| Accuracy  | 0.9991 |

## Training Data

- **Synthetic travel NER dataset**: 15,000 generated samples with 323 template families
- **ATIS (mapped)**: 5,255 flight-booking samples with label remapping to project schema
- **Total after deduplication**: 19,165 samples (train 15,306 / val 1,886 / test 1,973)

## Training Configuration

- Base model: `xlm-roberta-base`
- Epochs: 5  |  Batch size: 32  |  LR: 2e-05
- LR scheduler: cosine  |  Warmup ratio: 0.06  |  fp16: True

## Usage

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

model_path = "your-hf-username/ai-travel-planner-ner"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model     = AutoModelForTokenClassification.from_pretrained(model_path)

ner = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
print(ner("I want a 7-day trip to Paris for 2 people with a budget of $2000 in July"))
```
