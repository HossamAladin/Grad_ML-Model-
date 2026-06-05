# ML_PROJECT_MEMORY_FULL.md

**Permanent Memory Document — AI/ML Portion of the AI Travel Planner Graduation Project**

**Purpose of this file:** If the repository disappears tomorrow and all chat history is lost, another ML engineer or AI assistant must be able to continue the ML work using ONLY this document. This is not a summary. This is the reconstructed full story: reasoning, decisions, experiments, architecture, training methodology, dataset methodology, failures, fixes, and lessons learned.

**Last reconstructed:** 2026-05-09 (from repository state + Cursor conversation history + artifacts on disk).

**Primary authors of the ML work:** Graduation project team; substantial ML engineering performed in Cursor-assisted sessions.

---

# SECTION 1 — PROJECT ML OVERVIEW

## 1.1 What the AI System Is

The **AI Travel Planner** is a modular NLP/ML system that accepts a user's natural-language travel request (English now; Arabic later via translation) and produces a structured, realistic travel itinerary.

Example user input:

```text
"I want a 10-day budget trip across Italy focused on history and food."
```

The system must:

1. **Understand** unstructured text.
2. **Extract** structured travel constraints (where, when, how long, budget, group, style, activities).
3. **Judge** whether the request is realistic enough to plan.
4. **Enrich** with live external data (attractions, weather, currency).
5. **Generate** a natural-language itinerary via an LLM.

The ML portion of this project covers steps 1–3 primarily. Step 4 is API integration (backend). Step 5 is LLM prompt engineering (planned: LLaMA 3 8B).

## 1.2 What ML Problems the System Solves

| Problem | ML Component | Why ML |
|---------|--------------|--------|
| **Structured entity extraction from free text** | NER (XLM-RoBERTa token classification) | Users do not fill forms; they write sentences with entities in arbitrary order, with typos, shorthand, and missing fields. |
| **Feasibility / completeness judgment** | XGBoost multi-class classifier (+ rule-derived tags) | After extraction, numeric features (budget ratio, duration, destination cost tier) determine if the trip is planable. Pure rules are brittle; pure LLM is slow/expensive for every request. |
| **Itinerary generation** (not yet built in ML repo) | LLaMA 3 8B (planned) | Generation needs creativity and fluency; extraction should NOT be delegated to the LLM. |

## 1.3 Why ML Is Needed (vs. Rules or Regex Alone)

Early project discussions considered regex and slot-filling templates. These were rejected as the **primary** extraction mechanism because:

- Travel requests have **high syntactic variety**: "Paris 5 days $2k", "Plan a romantic getaway to Paris for a week under 3000 dollars", "nyc weekend trip, 2 adults, cheap".
- **Multi-word entities** span tokens: "Southeast Asia", "a family of 6", "5000 dirhams".
- **Entity order varies** across templates and real users.
- **Noise** (typos, casual phrasing) breaks brittle patterns.

Regex/template systems are still used **inside dataset generation** (synthetic NER) and **inside feasibility feature engineering** (parsers in `entity_handler.py`), but **inference-time extraction** is delegated to a fine-tuned NER model.

## 1.4 Why Pure Rule-Based Feasibility Was Rejected as Sole Solution

Feasibility could be implemented as:

```text
if budget_usd < estimated_total_cost: infeasible
```

This works for obvious cases but fails on:

- **Partial completeness** (missing budget but expensive destination).
- **Ambiguous budgets** ("low budget", "around 2k").
- **Combined soft constraints** (season mismatch + slightly low budget).
- **Context** where borderline cases should be `partial` not binary reject.

**Final decision:** XGBoost on tabular features derived from NER output, trained on synthetic + rule-labeled real hotel data, with diagnostic tags for explainability. A lightweight rule layer remains for hard constraints at inference (documented in feasibility design; `date_out_of_range` is rule-only at runtime).

## 1.5 Overall AI Architecture (As Built and Planned)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                         USER (English or Arabic)                         │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │   Language Detection (future)  │
                    └───────────────────────────────┘
                                    │
              Arabic? ──────────────┼────────────── English
                 │                │                │
                 ▼                │                │
    ┌────────────────────┐       │                │
    │ MarianMT / NLLB      │       │                │
    │ Arabic → English     │       │                │
    └────────────────────┘       │                │
                 │                │                │
                 └────────────────┼────────────────┘
                                  ▼
                    ┌───────────────────────────────┐
                    │  NER: XLM-RoBERTa-Base         │  ✅ TRAINED
                    │  HuggingFace token-classification│
                    │  7 entity types, BIO, 15 labels │
                    └───────────────────────────────┘
                                  │
                                  ▼
              Structured entities (text spans per type)
              LOCATION, DATE, DURATION, BUDGET,
              GROUP_SIZE, TRAVEL_TYPE, ACTIVITY
                                  │
                                  ▼
                    ┌───────────────────────────────┐
                    │  entity_handler.py (bridge)    │  ✅ BUILT
                    │  NER dict → 9 numeric features │
                    │  + 9 diagnostic tags           │
                    │  + human explanation string    │
                    └───────────────────────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────────┐
                    │  Feasibility: XGBoost          │  ✅ TRAINED
                    │  3-class: feasible/partial/    │
                    │           infeasible           │
                    └───────────────────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    │ infeasible / partial?      │
                    │ → explain + ask user       │
                    └─────────────┬─────────────┘
                                  │ feasible or partial+continue
                                  ▼
                    ┌───────────────────────────────┐
                    │  Backend APIs                  │  🔜 NOT ML
                    │  OpenTripMap, OpenWeather,     │
                    │  ExchangeRate                  │
                    └───────────────────────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────────┐
                    │  LLM: LLaMA 3 8B               │  🔜 NOT STARTED
                    │  Itinerary generation          │
                    └───────────────────────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────────┐
                    │  Translation back to Arabic    │  🔜 LATER
                    └───────────────────────────────┘
```

## 1.6 Relationship Between Components

| Stage | Input | Output | Depends On |
|-------|-------|--------|------------|
| Translation | Raw Arabic text | English text | NER is English-only by design |
| NER | English sentence | Entity spans (strings) | Trained on merged synthetic+ATIS |
| entity_handler | NER dict/list | 9 floats + tags | knowledge_base cost tiers, parsers |
| Feasibility XGBoost | 9-feature vector | class + probabilities | Trained CSV schema |
| APIs | LOCATION, dates | POIs, weather, FX | External services |
| LLM | Structured prompt | Itinerary prose | NER + APIs + feasibility |

**Critical separation:** The NER model never sees feasibility labels. The feasibility model never sees raw text (only numeric features). The LLM never performs entity extraction.

## 1.7 Why English-Only NER Training (Arabic via Translation)

Decision made early in project context (`ai_travel_planner_full_project_context_and_architecture.md`):

- Train all core models on **English**.
- Add Arabic through **translation layer** (MarianMT or NLLB).
- Rationale: faster iteration, cleaner NER labels, avoids mixed-script annotation complexity.

**Consequence for ML engineering:** All Arabic-influenced synthetic NER samples were **removed** during production refactor (CR1). The NER model is explicitly **not** multilingual-trained despite XLM-RoBERTa supporting multilingual inference—the choice was project-scope management, not model incapability.

---

# SECTION 2 — CHRONOLOGICAL ML HISTORY

This section reconstructs the ML journey from first discussions through current state, including reasoning that is NOT obvious from the codebase alone.

## 2.1 Phase 0 — Architecture and Model Selection (Pre-Implementation)

**Source:** `ai_travel_planner_full_project_context_and_architecture.md`

Initial architecture document established:

- **NER:** XLM-RoBERTa-Base (encoder, token classification).
- **Feasibility:** "Classification model" — options listed: RoBERTa, XLM-R, logistic regression, XGBoost, hybrid.
- **LLM:** LLaMA 3 8B for itinerary only.
- **Translation:** MarianMT or NLLB for Arabic.
- **APIs:** OpenTripMap, OpenWeather, ExchangeRate (not Google Places — billing/credit card).

**Datasets initially named for NER:**

1. SNIPS Built-in Intents
2. ATIS
3. MultiNERD (for generalization)
4. Custom synthetic travel examples (mandatory)

**MultiNERD:** Listed in architecture doc as planned for robustness. **Never integrated in the actual pipeline.** The final merged dataset uses synthetic + ATIS only. MultiNERD was deprioritized when synthetic generation scaled to 15k+ templates and ATIS provided real travel queries.

## 2.2 Phase 1 — First Synthetic NER Pipeline (Pre-Audit)

An initial synthetic NER generation system existed with:

- Template-based generation
- Vocabulary banks in `schema.py`
- BIO labeling
- Some Arabic/transliteration samples
- Known bugs (documented later as CR1–CR6)

**User request:** Senior NLP auditor review ONLY — no implementation. Audit identified strengths (BIO engine, label schema) and critical risks (Arabic samples, span matching, noise corrupting entities, template issues).

## 2.3 Phase 2 — Production Refactoring (CR1–CR6)

**User mandate:** PRODUCTION-LEVEL REFACTORING + BUG FIXING + STABILIZATION. Not a redesign from scratch.

### CR1 — Arabic / Transliteration Samples Removed

- **Problem:** Arabic-influenced samples had broken BIO alignment; NER model is English-only; translation handles Arabic separately.
- **Fix:** Removed from `augmentor.py`; all Arabic-specific augmentation logic deleted.
- **Impact:** Cleaner English training distribution; no false multilingual signal.

### CR2 — Hardcoded-Location Template Annotation Failures

- **Problem:** Some templates had hardcoded locations that failed span matching.
- **Fix:** Template corrected/removed in `templates.py`.

### CR3 — Punctuation-Attached Token BIO Failures

- **Problem:** `str.find()` span matching and punctuation-attached tokens caused wrong BIO spans.
- **Fix:** `bio_labeler.py` — token-start boundary checks, `ts < span_end` logic, word-boundary guards.

### CR4 — Noise Injection Corrupting Entity Spans

- **Problem:** Noise applied before/during labeling mutated entity text.
- **Fix:** Noise moved **post-labeling**, O-token only (except `full_lowercase`), in `generator.py`.

### CR5 — All-O Casual Templates

- **Problem:** Some casual templates produced no entities or empty slot schemas.
- **Fix:** Empty slot schema entries removed; templates validated.

### CR6 — "solo" Labeling Ambiguity

- **Problem:** "solo" appeared in both TRAVEL_TYPES and GROUP_SIZES; "budget" overlapped BUDGET and TRAVEL_TYPE vocab.
- **Fix:** `"solo"` removed from `TRAVEL_TYPES`; `"budget"` renamed to `"budget-friendly"` in travel types; shorthand samples corrected.

## 2.4 Phase 3 — Pre-Training Colleague Audit

Automated senior-NLP audit (2026-05-08) conclusion: **GO for large-scale generation and first training run.**

Minor issues noted (not blocking):

- Stratified split `max(1,...)` edge case for rare fingerprints
- Shorthand pool shallow copy (fixed later with deepcopy)
- `resolve_date()` duplicate phrasings
- ATIS loader split_name scoping (low risk)
- No numpy/torch in `seed_everything()` (fixed)
- Paraphrase augmentation occasional broken grammar (accepted at 8% rate)
- Synthetic overfitting risk at scale (medium — mitigated by dedup, ATIS, paraphrase)
- `"budget"` / TRAVEL_TYPE confusion (partially addressed by rename)

**User approved three fixes before generation:**

1. Add numpy/torch seeding to `seed_everything()`
2. Deep-copy shorthand pool samples
3. Budget travel type rename / disambiguation

## 2.5 Phase 4 — Final NER Dataset Generation

**Target:** ~17,000–21,000 merged samples.

**Configuration changes:**

- `TARGET_SAMPLES`: 12,000 → **15,000** (compensate for SNIPS yielding 0)
- `MAX_PUBLIC_SAMPLES_PER_SOURCE`: 2,000 → **6,000** (capture full ATIS)

**Pipeline run:** `python run_pipeline.py` → output `data/final_merged_dataset/`

**SNIPS failure (critical discovery):**

- HuggingFace `snips_built_in_intents` provides **intent classification only**, NOT slot/NER annotations.
- Loader rewritten to skip with informative message; synthetic volume increased instead.

**ATIS loader rewrite (critical fix):**

- Original loader expected `ner_tags` integer field — wrong for `tuetschek/atis`.
- Correct format: `text` (string) + `slots` (space-separated IOB tag string).
- After fix: thousands of usable ATIS samples merged.

**Final NER dataset (on disk):**

| Split | Count |
|-------|-------|
| Train | 15,306 |
| Validation | 1,886 |
| Test | 1,973 |
| **Total** | **19,165** |

Validation: `validation_report.json` — **PASS**, 0 invalid BIO, 0 empty, 0 all-O.

## 2.6 Phase 5 — NER Training on Kaggle

**Notebook:** `train_final_ner_model.ipynb` (generated by `make_notebook.py`)

**Kaggle dataset:** `hossamaladdin7/ner-gradproject` → path `/kaggle/input/ner-gradproject/final_merged_dataset/hf_dataset/`

**Training environment issues encountered and fixed (conversation history):**

| Issue | Symptom | Fix |
|-------|---------|-----|
| Read-only input filesystem | `datasets.map()` cache write to `/kaggle/input/...` | Set `HF_DATASETS_CACHE`, `TRANSFORMERS_CACHE` to `/kaggle/working/`; `keep_in_memory=True` |
| Nested `label_map.json` | `TypeError: int() ... dict` | Access `label_map_raw["label2id"]` |
| `evaluation_strategy` deprecated | `TrainingArguments` TypeError | Renamed to `eval_strategy` |
| `tokenizer` in Trainer removed | Trainer TypeError | Removed `tokenizer=` from Trainer |
| NaN train loss in logs | `train_loss: NaN` in history | Known HF logging quirk; eval metrics healthy |
| numpy int64 JSON | `json.dump` fails on metrics | `to_serializable()` helper |
| Large model download | `FileLink` invalid for 820MB zip | HuggingFace Hub upload recommended |
| HF 403 on `create_repo` | Token namespace permissions | User creates repo manually on HF |
| HF 404 on upload | Wrong `repo_id` typo | Corrected username |

**Final NER test metrics** (`Outputs/ner_model_final/test_metrics.json`):

- Accuracy: **0.9991**
- F1: **0.9978**
- Per-entity F1: 0.990–1.000 across all 7 types

**Model published:** HuggingFace (user repo; README references `ai-travel-planner-ner` pattern).

**Inference smoke tests (conversation):** Pipeline tested on diverse queries including typos ("barcalona", "nextt month"), shorthand, multi-location, currency ("5000 dirhams"), partial extractions.

## 2.7 Phase 6 — Feasibility Model Design Discussions

After NER completion, user provided detailed feasibility architecture:

- **Recommended:** XGBoost + rule engine hybrid (NOT fine-tuned BERT, NOT LLM prompting per request).
- **Input:** Structured features from NER (22 features in research phase; 9 in final training CSV).
- **Output:** 3-class flag + 10 multi-label diagnostic tags.
- **Training data:** 5k–8k synthetic, rule-labeled (expanded later).

**Rejected alternatives:**

| Approach | Why Rejected |
|----------|--------------|
| Fine-tuned BERT/XLM-R for feasibility | Input already structured; tabular XGBoost faster, explainable, no GPU at inference |
| LLM-only feasibility | Too slow/expensive per request; poor calibration |
| Rules only | Cannot handle borderline partial cases |
| DistilBERT ensemble | Appeared in `feasibility_model_architecture.svg` early diagram; final plan chose XGBoost explicitly |

## 2.8 Phase 7 — Feasibility Implementation (Phases 1–4)

### Phase 1 — Knowledge Base (`feasibility_model/core/knowledge_base.py`)

- 126 NER vocabulary locations mapped to cost tiers (1–5), min days, seasons, activities.
- `MIN_DAILY_BUDGET_USD` per tier for rule engine.
- Self-test: 100% location coverage from NER vocab.

### Phase 2 — Feature Extractor (`feasibility_model/core/feature_extractor.py`)

- 22-feature vector for rule engine / research.
- Parsers: duration, budget (multi-currency), group size, travel type, date.
- Bug fixed: `lstrip("BI-")` on `"BUDGET"` → `"UDGET"`; replaced with proper BIO prefix check.

### Phase 3 — Synthetic Feasibility Generator

- `data_generator/generator.py`, `labels.py`, `slots.py`, `exporter.py`, `run.py`
- 6,000 synthetic samples (seed=42), stratified 4800/601/599
- Distribution tuning saga (conversation):
  - Initial run: 51% infeasible (too high) — fixed with coherence pass + single-violation injection
  - `missing_required_info` underrepresented (0.4%) — weight bumped to 0.222
  - `duration_too_short` underrepresented — weight bumped to 0.167
  - Flag distribution skewed after MRI weight increase — **`missing_required_info` reclassified from HARD to SOFT** (semantic: incomplete ≠ impossible)
  - `PROB_VIOLATION` tested at 0.40 then restored to **0.45**
  - Final synthetic distribution: ~49% feasible / 33% partial / 18% infeasible

### Phase 4 — Real Hotel Data + Merge

- `process_real_data.py` merged:
  - 4,800 synthetic (regenerated in-memory for idempotency)
  - 9,000 from Hotel Booking Demand (3k base × 3 variants)
  - 6,000 from Hotel Reservations (2k base × 3 variants)
- Val/test remain **pure synthetic** (601/599 rows)
- `date_out_of_range` column dropped (always 0)
- Final train: **19,800 rows**

### Phase 5 — XGBoost Training

- Notebook: `feasibility_model/train-feasibility-model.ipynb`
- Kaggle dataset: `Travel_feasiblltycheckdata`
- HF repo: `hossamaladdin/feasbillty_check_travel`

**Test metrics** (`feasibility_model/Outputs/evaluation_metrics.json`):

- Accuracy: 82.47%
- Weighted F1: 81.90%
- Macro F1: 79.17%
- Best iteration: 135, val mlogloss: 0.4492
- Weakness: **infeasible recall 56%** — often predicted as partial (acceptable UX: user still warned)

## 2.9 Phase 8 — Backend Bridge

- `backend/entity_handler.py` built: NER dict → 9 features + tags + `explain_feasibility()`
- Uploaded to HF repo alongside model pickles and `requirements.txt`

---

# SECTION 3 — ENTITY EXTRACTION PROBLEM

## 3.1 Why NER Exists

The travel planner cannot call APIs or an LLM with reliable structured prompts unless it knows:

- **Where** the user wants to go
- **When** (approximate)
- **How long**
- **Budget**
- **Group size**
- **Travel style**
- **Desired activities**

Users express these in free text, often incompletely, in any order, with colloquialisms.

NER is the **first AI component** because every downstream stage consumes structured entities.

## 3.2 Why Structured Extraction Precedes Recommendation

The LLM itinerary generator is intentionally **not** responsible for extraction because:

1. LLMs hallucinate numbers and destinations.
2. Extraction errors poison API calls (wrong city → wrong weather/POIs).
3. Feasibility needs numeric features, not prose.
4. Debugging is impossible if one model does everything.

## 3.3 Entity Schema (Final)

| Entity | Definition | Examples | Edge Cases |
|--------|------------|----------|------------|
| **LOCATION** | Destination city, country, or region | Paris, Japan, Southeast Asia, the Maldives | Multi-location ("Rome and Florence"); typos ("barcalona"); articles ("the Maldives") |
| **DATE** | Temporal intent (month, season, relative) | in July, next month, this summer, during Eid | Vague ("soon"); seasons spanning months; no exact calendar date required |
| **DURATION** | Trip length | 5 days, a week, 3 nights, one month | Nights vs days; "long weekend"; shorthand "10d" |
| **BUDGET** | Monetary constraint | $2000, 5000 dirhams, low budget, shoestring | Split tokens ("$" + "2000"); multi-currency; vague descriptors |
| **GROUP_SIZE** | Number of travelers | 2 people, solo, a couple, a family of 6 | "solo" is GROUP_SIZE not TRAVEL_TYPE (CR6); implied counts |
| **TRAVEL_TYPE** | Style/motive of trip | romantic, luxury, backpacking, family, business | Multiple types in one request; overlap with ACTIVITY ("food" as type vs activity) |
| **ACTIVITY** | Specific activity interest | museums, hiking, food tours, beach | Multi-activity; activity vs destination mismatch (feasibility concern) |

## 3.4 Multi-Entity and Incomplete Requests

Real users often provide subsets:

- `"trip to Japan"` → LOCATION only
- `"500 bucks, beach vacation, 4 nights"` → BUDGET, TRAVEL_TYPE, DURATION; no LOCATION

The NER model must extract **what is present** without inventing missing slots. Feasibility + backend handle missing fields.

---

# SECTION 4 — BIO TAGGING SYSTEM

## 4.1 BIO Format

For each whitespace token, assign:

- **B-ENTITY** — beginning of a multi-token entity span
- **I-ENTITY** — inside continuation of same entity type
- **O** — outside any entity

**15 labels total:** O + 7 entity types × (B + I) = 1 + 14 = 15.

Canonical mapping in `core/bio_labeler.py` → exported `data/final_merged_dataset/label_map.json`.

## 4.2 Why BIO Was Selected

Alternatives considered in general NER practice:

| Format | Pros | Cons | Decision |
|--------|------|------|----------|
| BIO | Standard, works with CRF/transformer heads, handles multi-word | Needs transition validation | **Chosen** |
| BIOES (BILOU) | Explicit single-token entities | More labels, not needed for our entity lengths | Not used |
| Span-based (start/end indices) | Direct | Harder with subword tokenizers | Not used |
| Sequence tagging per entity type | Multi-label | 7× sequence length complexity | Not used |

## 4.3 Annotation Rules (Synthetic Pipeline)

1. Templates define `slot_schema`: list of `(slot_key, ENTITY_TYPE)` in intended resolution order.
2. `find_entity_span()` locates entity text in token list with **cursor advancement** and **word-boundary guard** (`_is_word_boundary`).
3. Overlapping spans rejected.
4. BIO transitions validated: I- must follow B- or I- of same type; orphan I- promoted to B- in public dataset remapping (`_fix_bio_transitions`).
5. Punctuation attached to tokens: label applies to token if span starts at token start (CR3).

## 4.4 Example

```text
Sentence: Plan a 5 day trip to Paris for 2 people with 1000 dollars

Tokens:  [Plan, a, 5, day, trip, to, Paris, for, 2, people, with, 1000, dollars]
Labels:  [O,    O, B-DURATION, I-DURATION, O, O, B-LOCATION, O, B-GROUP_SIZE, I-GROUP_SIZE, O, B-BUDGET, I-BUDGET]
```

## 4.5 Tokenizer Alignment (XLM-RoBERTa)

**File:** `core/xlm_preprocessor.py`

**Problem:** Dataset uses whitespace tokens; XLM-RoBERTa uses SentencePiece subtokens. One word → multiple subtokens.

**Solution:** `word_ids()` alignment:

- First subtoken of each word → real label ID
- Continuation subtokens → **-100** (ignored in loss)
- Special tokens ([CLS], [SEP], pad) → **-100**

**Design choice:** First-subtoken-only labeling (not propagating I- to subtokens). Standard HuggingFace NER tutorial approach.

**max_length:** 128 (dataset mean ~9.8 tokens, p95 = 17 — 128 is ample).

## 4.6 Training Implications

- `DataCollatorForTokenClassification` pads batches; labels padded with -100.
- `seqeval` evaluation uses word-level labels after argmax on non-masked positions.
- Export format: `ner_tags` as string Sequence in HF dataset; `label_ids` as int sequence for direct Trainer use.

---

# SECTION 5 — NER DATASET DESIGN

## 5.1 Why Synthetic Generation

| Approach | Verdict |
|----------|---------|
| Manual labeling 15k+ samples | Rejected — too slow for graduation timeline |
| Public datasets only | Rejected — schema mismatch, SNIPS lacks NER on HF |
| LLM-generated labels | Not used — control/reproducibility concerns |
| **Template + vocabulary synthetic** | **Chosen** — deterministic, scalable, domain-controlled |

## 5.2 Template System

**File:** `core/templates.py`

**323 templates** across 12 families:

- SIMPLE, MEDIUM, COMPLEX
- CASUAL, QUESTION, IMPERATIVE
- BUDGET_LED, DURATION_LED, GROUP_LED
- MULTI_LOCATION, CONSTRAINT, CONVERSATIONAL

Templates use slot notation: `{LOC}`, `{DUR}`, `{BUD}`, etc., resolved via `core/generator.py`.

## 5.3 Vocabulary Banks

**File:** `core/schema.py`

- ~126 locations (city/country/region)
- Durations (days, nights, weeks, shorthand)
- Budgets (USD, EUR, GBP, vague)
- Group sizes (numeric, implied including "solo")
- 25 travel types (solo removed from travel types — CR6)
- ~40 activities
- Dates (months, seasons, relative)
- **19 domain profiles** (honeymoon, adventure, budget, luxury, family, food, cultural, beach, hiking, nature, nightlife, shopping, wellness, eco, cruise, solo, business, historical, photography)

Domain profiles bias vocabulary sampling (~70% domain-specific when profile active).

## 5.4 Complexity Tiers

From `core/config.py`:

- simple: 30%
- medium: 50%
- complex: 20%

## 5.5 Augmentation

**File:** `core/augmentor.py`

- **Paraphrase augmentation** (~8%): single-token synonym replacement; occasional ungrammatical output accepted.
- **Balance booster:** targets under-represented entity types when presence < 20%.
- **Arabic samples:** REMOVED (CR1).

## 5.6 Noise Injection

**File:** `core/generator.py` (post-labeling, CR4)

- Rate: 18% of samples
- Types: `lowercase_o`, `typo_o`, `drop_filler`, `full_lowercase`
- Only O-tokens affected (entity spans protected)

## 5.7 Shorthand Samples

~7% of batch: ultra-casual queries ("3 days paris low budget", "solo backpacking Southeast Asia one month"). Deep-copied from pool (not shallow copy) after fix.

## 5.8 Validation

**File:** `core/validator.py`

- BIO sequence validation per sample
- Exact deduplication (normalized sentence key)
- Near-duplicate: 3-gram Jaccard ≥ 0.85
- Entity distribution audit
- Stratified split by entity fingerprint

## 5.9 Quality Gates Passed

Final `validation_report.json`: 0 invalid BIO across all splits.

---

# SECTION 6 — PUBLIC DATASET INTEGRATION

## 6.1 ATIS

**Source:** HuggingFace `tuetschek/atis`

**Format:**

```python
example["text"]   # "i want to fly from boston to denver"
example["slots"]  # "O O O O B-fromloc.city_name O B-toloc.city_name"
```

**Mapping:** `_ATIS_SLOT_TO_ENTITY` in `public_datasets.py` — conservative; unmapped slots → O.

**Useful slots mapped:**

- LOCATION: city_name, airport_name, state_name, country_name, ...
- DATE: depart_date.*, month_name, date_relative, ...
- DURATION: period_of_stay, connect
- BUDGET: cost_relative, fare_amount
- TRAVEL_TYPE: round_trip, class_type

**Post-processing:** `_fix_bio_transitions`, `validate_bio_sequence`, discard all-O.

**Yield:** ~5,255+ usable samples in final merge (README); config allows up to 6,000.

**Historical bug:** Initial loader read wrong fields → 0 samples. Fixed by parsing `text`+`slots`.

## 6.2 SNIPS

**Investigated:** `snips_built_in_intents` on HuggingFace.

**Discovery:** Intent classification labels ONLY — **no slot annotations**.

**Decision:** Skip entirely; log message; compensate with higher `TARGET_SAMPLES`.

**Lesson:** Always inspect HF dataset `features` before assuming NER compatibility.

## 6.3 MultiNERD

Mentioned in original architecture for generalization. **Never loaded in `run_pipeline.py`.** Deprioritized after synthetic scale-up + ATIS merge.

## 6.4 Merge and Dedup Strategy

1. Generate synthetic batch
2. Paraphrase + balance boost
3. Load public samples
4. `merge_with_dedup`: synthetic wins on exact sentence match (case-insensitive)
5. Near-dedup within pipeline validation
6. Stratified split 80/10/10

## 6.5 Final Entity Distribution (Full Dataset)

From `dataset_summary.json`:

| Entity | Presence % |
|--------|------------|
| LOCATION | 81.14% |
| DURATION | 37.68% |
| DATE | 23.77% |
| BUDGET | 28.65% |
| TRAVEL_TYPE | 25.43% |
| GROUP_SIZE | 18.59% |
| ACTIVITY | 12.98% |

All 7 types present in train. ACTIVITY is rarest — monitor in production.

---

# SECTION 7 — NER PIPELINE IMPLEMENTATION

## 7.1 `core/generator.py`

- **Purpose:** Assemble sentences from templates + resolved slots; BIO label; optional noise.
- **Inputs:** Template pools, vocabulary, domain profile, complexity tier.
- **Outputs:** `{tokens, ner_tags, label_ids, meta}` dicts.
- **Key logic:** Slot resolution order, `find_entity_span` with cursor, post-label noise (CR4).

## 7.2 `core/bio_labeler.py`

- **Purpose:** Single source of truth for `ENTITY_TYPES`, `LABEL2ID`, `ID2LABEL`, `NUM_LABELS=15`.
- **Key logic:** Span finding, overlap detection, transition validation, self-tests (punctuation, multi-word, boundaries).

## 7.3 `core/validator.py`

- **Purpose:** Quality gates, dedup, stratified split, distribution reports.
- **Key logic:** Entity fingerprint stratification; near-dup Jaccard; `max(1,...)` floor per fingerprint group (known edge case).

## 7.4 `core/augmentor.py`

- **Purpose:** Paraphrase + balance booster. Arabic removed (CR1).

## 7.5 `core/export.py`

- **Purpose:** JSONL, CSV, HuggingFace `DatasetDict` export.
- **Note:** `ner_tags` as `Sequence(Value("string"))` intentional; `label_ids` for int path.

## 7.6 `core/public_datasets.py`

- **Purpose:** ATIS load/map; SNIPS skip; merge dedup.

## 7.7 `core/config.py`

- Centralized hyperparameters: seed, targets, noise, split ratios, dedup threshold, public flags.

## 7.8 `core/xlm_preprocessor.py`

- **Purpose:** `word_ids()` alignment, `DatasetPreprocessor` wrapper, `debug_alignment()` utility.

## 7.9 `run_pipeline.py`

CLI orchestration: self-test → generate → augment → public merge → validate → split → export.

## 7.10 `make_notebook.py` / `train_final_ner_model.ipynb`

Production Kaggle training notebook with 20 sections: setup, tokenization, Trainer, visualizations, seqeval, model card, HF upload prep.

---

# SECTION 8 — BUGS AND FIXES (COMPLETE ENGINEERING LOG)

| ID | Problem | Root Cause | Impact | Fix | Result |
|----|---------|------------|--------|-----|--------|
| CR1 | Arabic samples broken | Transliteration + English BIO mismatch | Corrupt training signal | Remove all Arabic augmentation | Clean English-only data |
| CR2 | Template annotation fail | Hardcoded location template | Wrong/missing labels | Fix/remove template | Valid spans |
| CR3 | Punctuation BIO errors | Span end inclusive logic | Wrong I-/B- on attached punct | Token-start boundary fix | Self-tests pass |
| CR4 | Noise breaks entities | Pre-label mutation | Entity corruption | Post-label O-only noise | Safe augmentation |
| CR5 | All-O templates | Empty slot schemas | Useless samples | Remove/fix templates | No all-O in export |
| CR6 | solo/budget ambiguity | Duplicate vocab across types | Label confusion | solo→GROUP_SIZE only; budget-friendly type | Cleaner semantics |
| — | ATIS 0 samples | Wrong HF field access | No public data | Parse text+slots | ~5k ATIS merged |
| — | SNIPS 0 samples | No NER labels in HF dataset | False expectation | Skip + message | Synthetic compensation |
| — | Shorthand pool corruption risk | Shallow `.copy()` | Pool mutation risk | `deepcopy` | Safe |
| — | Reproducibility gap | Only `random.seed` | Non-deterministic train | numpy/torch seed | Full seed |
| — | Windows Unicode print | █ → in PowerShell | Crashes on report | ASCII replacements | Runs on Windows |
| — | Kaggle RO filesystem | datasets cache on input | map() crash | working cache + keep_in_memory | Training runs |
| — | label_map nested JSON | Notebook expected flat dict | Cell 6 crash | `["label2id"]` access | Fixed |
| — | evaluation_strategy rename | transformers ≥4.46 API | TrainingArgs error | `eval_strategy` | Fixed |
| — | Trainer tokenizer param | Deprecated | Trainer init error | Removed param | Fixed |
| — | JSON numpy types | int64 in metrics | Save crash | to_serializable() | Fixed |
| — | feature_extractor lstrip bug | `lstrip("BI-")` on "BUDGET" | budget_usd None | Proper prefix strip | Tests pass |
| — | Feasibility 51% infeasible | Multi-violation + random baseline | Bad class balance | Coherence pass + single violation | ~49/33/18 |
| — | MRI tag 0.4% fire rate | Low violation weight | Untrainable tag | Weight 0.222 | ~10% fire rate |
| — | Flag skew after MRI fix | MRI was HARD tag | 26% infeasible | MRI → SOFT tag | 48/33/19 restored |
| — | Synthetic CSV overwrite | process_real_data re-run | feat_* columns missing | In-memory regeneration | Idempotent merge |
| — | entity_handler KB import | sys.path | Paris→default tier | Insert project root | Correct tiers |

---

# SECTION 9 — MODEL SELECTION PROCESS

## 9.1 NER Model Candidates

| Model | Considered | Decision |
|-------|------------|----------|
| **XLM-RoBERTa-Base** | Yes | **Selected** — multilingual-capable encoder, strong NER, HF ecosystem, Kaggle-feasible |
| mBERT | Yes | Similar; XLM-R preferred for consistency |
| BERT-base-uncased | Yes | English-only; less future-proof for Arabic path |
| GPT / LLaMA for NER | Discussed | **Rejected** — wrong task type, expensive |
| CRF on embeddings | Classic | **Rejected** — transformer end-to-end simpler |

**Tradeoffs accepted:** XLM-R larger than DistilBERT; worth it for NER F1 and multilingual tokenizer if needed later.

## 9.2 Feasibility Model Candidates

| Model | Considered | Decision |
|-------|------------|----------|
| **XGBoost** | Yes | **Selected** — tabular features, fast CPU inference, feature importance |
| XLM-R classifier | Yes | **Rejected** — overkill on structured numbers |
| Logistic regression | Yes | **Rejected** — weaker on non-linear budget interactions |
| Pure rules | Yes | **Rejected alone** — used for labeling + runtime supplement |
| DistilBERT (SVG diagram) | Appeared early | **Not implemented** |

---

# SECTION 10 — NER TRAINING PIPELINE

## 10.1 Dataset

- Total: 19,165
- Train/val/test: 15,306 / 1,886 / 1,973

## 10.2 Hyperparameters (Final Run)

From `Outputs/reports/training_summary.json`:

| Parameter | Value |
|-----------|-------|
| model_name | xlm-roberta-base |
| num_epochs | 5 |
| batch_size | 32 (effective) |
| learning_rate | 2e-5 |
| weight_decay | 0.01 |
| warmup_ratio | 0.06 |
| lr_scheduler | cosine |
| max_length | 128 |
| fp16 | True |
| seed | 42 |
| eval_strategy | epoch |
| load_best_model_at_end | True |
| metric_for_best_model | f1 |
| early_stopping_patience | 2 |

## 10.3 Training Duration

~634 seconds total on Kaggle GPU (T4).

## 10.4 Best Checkpoint

Best validation F1: **0.9966** (epoch 5).

## 10.5 Export Artifacts

- `Outputs/ner_model_final/` — model, tokenizer, config, label maps, test_metrics.json, README, usage_example.py
- Figures and reports in `Outputs/reports/`, `Outputs/figures/`

## 10.6 Inference

```python
from transformers import pipeline
ner = pipeline("ner", model=..., tokenizer=..., aggregation_strategy="simple")
```

Aggregation merges subword pieces into span-level entities.

---

# SECTION 11 — NER RESULTS

## 11.1 Test Set Performance

| Metric | Value |
|--------|-------|
| Accuracy | 0.9991 |
| Precision | 0.9972 |
| Recall | 0.9983 |
| F1 | 0.9978 |

## 11.2 Per-Entity F1 (Test)

| Entity | F1 | Support (tokens) |
|--------|-----|------------------|
| ACTIVITY | 0.9904 | 312 |
| BUDGET | 1.0000 | 585 |
| DATE | 0.9959 | 615 |
| DURATION | 0.9980 | 749 |
| GROUP_SIZE | 1.0000 | 377 |
| LOCATION | 0.9984 | 2255 |
| TRAVEL_TYPE | 0.9971 | 522 |

## 11.3 Why Scores Are Very High

1. **Synthetic template structure** — model learns patterns like "trip to {LOC}".
2. **ATIS flight domain** — overlaps LOCATION/DATE/DURATION vocabulary.
3. **Dedup + validation** — no corrupt labels in eval set.
4. **Entity type count** — 7 types with consistent BIO conventions.

## 11.4 Risks and Overfitting Concerns

| Risk | Severity | Mitigation |
|------|----------|------------|
| Template memorization | Medium | Paraphrase, ATIS, noise, shorthand |
| Positional cues ("to {LOC}") | Medium | Manual spot-check 50–100 samples recommended |
| Rare ACTIVITY (13% presence) | Low-Medium | Lowest support; monitor production |
| Typo robustness | Low | Noise injection; inference tests show resilience |

## 11.5 Acceptability Verdict

**Accepted for graduation demo and backend integration.** Production would need real-user eval set and periodic retraining.

---

# SECTION 12 — FEASIBILITY MODEL (FULL DOCUMENTATION)

## 12.1 Why It Exists

NER extracts **what the user said**. Feasibility judges **whether a plan can be made** given budget, destination cost, duration, group, season, and completeness.

Outputs drive backend UX:

- `feasible` → proceed to APIs + LLM
- `partial` → warn, optionally proceed
- `infeasible` → explain problem tags, ask user to revise

## 12.2 Architecture Evolution

**Initial plan (architecture doc):** RoBERTa or XLM-R classifier on text+entities.

**Final plan (implemented):** XGBoost on 9 numeric features + diagnostic tags from rule engine.

**Research layer:** 22-feature `feature_extractor.py` for rule-based synthetic labeling.

**Production inference layer:** 9-feature `entity_handler.py` aligned to trained CSV columns.

## 12.3 Three-Class Output

| Class | Meaning | Typical trigger |
|-------|---------|-----------------|
| feasible | Budget covers estimated cost; constraints OK | budget_ratio ≥ 1.0 (real data); no tags (synthetic) |
| partial | Borderline or soft constraint violations | budget_ratio 0.65–0.85; 1–2 soft tags |
| infeasible | Hard constraint failure | budget_ratio < 0.65; HARD tags; 3+ soft tags |

### Flag Derivation (Synthetic Rule Engine)

From `feasibility_model/data_generator/labels.py`:

**HARD tags (force infeasible if fired):**

- budget_too_low
- duration_too_short
- location_unknown

**SOFT tags:**

- missing_required_info (reclassified from HARD — incomplete request is partial, not impossible)
- missing_budget
- missing_duration
- group_too_large
- season_mismatch
- activity_mismatch
- date_out_of_range (always 0 in training; runtime rule only)

**Flag rules:**

- No tags → feasible
- Any HARD → infeasible
- ≥3 soft → infeasible
- 1–2 soft only → partial

## 12.4 Nine Training Features (Final CSV Schema)

| Feature | Description |
|---------|-------------|
| duration_days | Parsed trip length |
| group_size | Traveler count |
| budget_usd | Total budget in USD |
| avg_daily_cost_usd | Destination daily cost estimate |
| estimated_total_cost | duration × group × avg_daily |
| budget_ratio | budget / estimated (KEY) |
| location_tier | 1=cheap, 2=mid, 3=expensive |
| travel_type_encoded | 0=budget, 1=standard, 2=luxury |
| is_peak_season | 1 if month in {6,7,8,12} |

**Dropped before training:** `date_out_of_range` (all zeros).

## 12.5 Knowledge Base (`knowledge_base.py`)

5-tier internal cost scale (1–5) mapped to 3-tier model scale:

- KB tiers 1–2 → model tier 1
- KB tier 3 → model tier 2
- KB tiers 4–5 → model tier 3

`MIN_DAYS` per destination (e.g., New Zealand 7, Southeast Asia 10).

`AVOID_MONTHS` / `BEST_MONTHS` for season rules.

`AVAILABLE_ACTIVITIES` per destination for activity_mismatch in synthetic generator.

## 12.6 Synthetic Data Generator

**Config highlights:**

- `PROB_VIOLATION = 0.45` — 45% of samples get one injected violation
- Single-violation injection (avoids tag combinatorial explosion)
- Coherence pass aligns non-violated dimensions to destination before/after violation
- `VIOLATION_WEIGHTS` tuned for tag fire rates (MRI 0.222, duration_too_short 0.167, ...)

**6,000 synthetic samples** → stratified split 4800/601/599.

## 12.7 Real Hotel Data Integration

### Hotel Booking Demand (`hotel_bookings.csv`)

- 3,000 filtered samples → 9,000 rows (feasible/partial/infeasible variants via budget scaling)
- Features from ADR, stay nights, adults+children, country→tier, market_segment→travel_type

### Hotel Reservations (`Hotel Reservations.csv`)

- Not_Canceled only; 2,000 → 6,000 rows
- location_tier=2 for all; room_type→travel_type encoding

### Variant labeling

- Feasible: budget_ratio = 1.0
- Partial: budget × uniform(0.65, 0.85)
- Infeasible: budget × uniform(0.25, 0.60); optional extra tags

**Val/test intentionally pure synthetic** — eval reflects designed tag distribution, not hotel booking bias.

## 12.8 XGBoost Training

```python
XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    early_stopping_rounds=30,
    random_state=42,
)
```

## 12.9 Label Encoder Critical Detail

`sklearn.preprocessing.LabelEncoder` **sorts classes alphabetically** on fit.

Even if you call `le.fit(["feasible", "partial", "infeasible"])`, the mapping is:

| ID | Class |
|----|-------|
| 0 | feasible |
| 1 | infeasible |
| 2 | partial |

**Backend MUST use saved `label_encoder.pkl`**, never assume manual order.

## 12.10 Test Results

| Metric | Value |
|--------|-------|
| Accuracy | 82.47% |
| Weighted F1 | 81.90% |
| Macro F1 | 79.17% |

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| feasible | 0.76 | 0.97 | 0.85 |
| infeasible | 0.85 | 0.56 | 0.67 |
| partial | 0.96 | 0.76 | 0.85 |

ROC-AUC (OvR): feasible 0.91, infeasible 0.93, partial 0.92.

## 12.11 `backend/entity_handler.py`

Bridge functions:

1. `ner_to_features(ner_output)` → 9 floats
2. `get_diagnostic_tags(features, ner_output)` → 9 binary tags
3. `explain_feasibility(label, tags, context)` → user string
4. `process(ner_output)` → convenience bundle

Accepts flat dict or HF pipeline list format.

**Defaults:**

- Missing BUDGET → 0.0 (infeasible signal)
- Missing GROUP_SIZE → 1
- Missing DURATION → 7
- Missing DATE → is_peak_season=0
- Missing TRAVEL_TYPE → 1
- Missing LOCATION → tier 2, avg_cost 75

## 12.12 HuggingFace Artifacts

**Repo:** `hossamaladdin/feasbillty_check_travel`

Files:

- `feasibility_model.pkl`
- `label_encoder.pkl`
- `evaluation_metrics.json`
- `entity_handler.py`
- `requirements.txt`
- `README.md`

**requirements.txt pins:**

- xgboost>=2.1.0,<3.0.0 (pickle compatibility critical)
- scikit-learn>=1.4.0,<2.0.0
- numpy, pandas, huggingface_hub

---

# SECTION 13 — AI SYSTEM RUNTIME FLOW

## 13.1 End-to-End Trace

```text
1. USER TEXT
   "Plan a romantic 5-day trip to Paris for 2 people in July with $2000"

2. [Optional] TRANSLATION
   Arabic → English via MarianMT/NLLB

3. NER (XLM-RoBERTa pipeline)
   → {LOCATION: Paris, DURATION: 5 days, BUDGET: $2000,
        GROUP_SIZE: 2 people, TRAVEL_TYPE: romantic, DATE: in July}

4. entity_handler.ner_to_features()
   → duration_days=5, group_size=2, budget_usd=2000,
     avg_daily_cost_usd=200, estimated_total_cost=2000,
     budget_ratio=1.0, location_tier=3, travel_type_encoded=2,
     is_peak_season=1

5. XGBoost predict + predict_proba
   → label=feasible (example), confidence per class

6. entity_handler.get_diagnostic_tags() + explain_feasibility()
   → tags={}, explanation="Your trip to Paris looks feasible..."

7. If feasible or partial-continue:
   APIs: OpenTripMap(Paris), OpenWeather(Paris), FX if needed

8. Build LLM prompt with structured fields + API results

9. LLM (LLaMA 3) generates day-by-day itinerary

10. [Optional] Translate response to Arabic
```

## 13.2 Stage Dependencies

- Feasibility **cannot run** without feature extraction from NER.
- APIs **should not run** if infeasible (save cost) — product decision.
- LLM **must not run** without LOCATION at minimum — backend validation.

---

# SECTION 14 — LESSONS LEARNED

## 14.1 What Worked Well

- Modular pipeline (NER → features → feasibility) — debuggable.
- Synthetic NER at scale with template families — fast iteration.
- Centralized `bio_labeler.py` label schema — no drift.
- `word_ids()` preprocessor — standard HF pattern, no surprises.
- Rule-labeled feasibility data — cheap labels, interpretable tags.
- Coherence pass in feasibility generator — clean single-tag samples.
- Kaggle + HuggingFace Hub — free GPU + model distribution.
- Pre-training audit before scale — caught issues early.

## 14.2 What Did Not Work

- Assuming SNIPS HF dataset has NER — wasted integration effort until inspected.
- Initial ATIS loader without inspecting schema — 0 samples until rewrite.
- Multi-violation feasibility generation — tag/flag distribution explosion.
- Treating `missing_required_info` as HARD — skewed infeasible class.
- Shallow copy on shorthand pool — latent corruption risk.
- `FileLink` for 820MB model on Kaggle — use HF Hub instead.

## 14.3 Dataset Lessons

- Always verify public dataset **features** and a **single raw example** before writing loaders.
- Synthetic data needs **dedup at multiple levels** (exact + near).
- Stratified split by entity fingerprint preserves rare combos (with known tiny-group edge case).
- For feasibility, **keep val/test on designed distribution** when mixing real biased data into train.

## 14.4 Training Lessons

- transformers API changes fast (`eval_strategy`, no `tokenizer` in Trainer) — pin versions in notebook.
- Kaggle input is read-only — cache directories must point to `/kaggle/working/`.
- LabelEncoder alphabetical sorting is a silent footgun — always ship encoder pickle.
- XGBoost pickle is version-sensitive — pin xgboost 2.1.x in requirements.

## 14.5 Evaluation Lessons

- NER F1 >0.99 on synthetic+ATIS does not guarantee real-user F1 — need live eval.
- Feasibility infeasible recall 56% — acceptable if UX treats partial as warning state.
- High feasible recall (97%) — good for not blocking valid trips.

## 14.6 AI Engineering Lessons

- **Do not use LLMs for structured extraction** in production pipelines when encoders suffice.
- **Do not use encoders for tabular feasibility** when XGBoost suffices.
- **Bridge layer** (`entity_handler`) is not optional — NER output format ≠ model input format.
- Document **label mappings** obsessively — silent mismatches break integration.

---

# SECTION 15 — CURRENT ML STATE

## 15.1 Complete and Production-Ready (ML Artifacts)

| Component | Status | Location / URL |
|-----------|--------|----------------|
| NER dataset (19,165) | ✅ Complete | `data/final_merged_dataset/` |
| NER model (XLM-R) | ✅ Trained & evaluated | `Outputs/ner_model_final/`, HF Hub |
| NER training notebook | ✅ Complete | `train_final_ner_model.ipynb` |
| NER pipeline code | ✅ Stable | `core/`, `run_pipeline.py` |
| Feasibility knowledge base | ✅ Complete | `feasibility_model/core/knowledge_base.py` |
| Feasibility feature extractor (22-feat) | ✅ Complete | `feasibility_model/core/feature_extractor.py` |
| Feasibility synthetic generator | ✅ Complete | `feasibility_model/data_generator/` |
| Feasibility dataset (19,800 train) | ✅ Complete | `feasibility_model/data/final_dataset/` |
| Feasibility XGBoost model | ✅ Trained | HF: `hossamaladdin/feasbillty_check_travel` |
| Feasibility training notebook | ✅ Complete | `feasibility_model/train-feasibility-model.ipynb` |
| Backend bridge | ✅ Complete | `backend/entity_handler.py` (also on HF) |
| HF requirements.txt | ✅ Uploaded | HF repo |

## 15.2 Not Built (ML / Integration)

| Component | Status |
|-----------|--------|
| LLaMA 3 itinerary generation | 🔜 Not started |
| Arabic translation integration | 🔜 Not started |
| Full backend `pipeline.py` orchestration | 🔜 Teammate scope |
| API enrichment (OpenTripMap, etc.) | 🔜 Not started |
| End-to-end automated tests | 🔜 Partial (self-tests only) |
| MultiNERD integration | ❌ Deprioritized / not done |
| SNIPS NER integration | ❌ Impossible on chosen HF dataset |
| `date_out_of_range` ML tag | ❌ Rule-only at runtime by design |

## 15.3 Key File Index for Continuation

```text
# NER
ai_travel_planner_full_project_context_and_architecture.md
core/schema.py, templates.py, bio_labeler.py, generator.py
core/validator.py, augmentor.py, export.py, public_datasets.py
core/config.py, xlm_preprocessor.py
run_pipeline.py, make_notebook.py
data/final_merged_dataset/
train_final_ner_model.ipynb
Outputs/ner_model_final/

# Feasibility
feasibility_model/core/knowledge_base.py
feasibility_model/core/feature_extractor.py
feasibility_model/data_generator/*.py
feasibility_model/data/final_dataset/
feasibility_model/train-feasibility-model.ipynb
feasibility_model/Outputs/evaluation_metrics.json
feasibility_model/ai_travel_planner_full_handoff.md

# Backend bridge
backend/entity_handler.py

# This document
ML_PROJECT_MEMORY_FULL.md
```

## 15.4 Recommended Next ML Steps (Optional)

1. Improve infeasible recall — more infeasible synthetic samples or class weights.
2. Real-user NER eval set (100+ manually labeled queries).
3. Wire `entity_handler` → XGBoost in backend with integration tests.
4. LLaMA 3 prompt template + few-shot examples using NER+API structured input.
5. MarianMT/NLLB translation smoke tests on Arabic travel queries.
6. Consider exporting feasibility model to ONNX if backend requires non-Python inference (not done).

## 15.5 Credentials and External Resources (Non-Secret References)

- Kaggle NER dataset slug: `hossamaladdin7/ner-gradproject`
- Kaggle feasibility dataset: `Travel_feasiblltycheckdata`
- HF NER model: user namespace (see `Outputs/ner_model_final/README.md`)
- HF feasibility model: `hossamaladdin/feasbillty_check_travel`

**Security note:** HuggingFace tokens were shared in chat during development. Rotate tokens if repository or chats are shared publicly. Do not commit tokens to git.

---

# APPENDIX A — NER LABEL MAP (CANONICAL)

```json
{
  "O": 0,
  "B-LOCATION": 1, "I-LOCATION": 2,
  "B-DATE": 3, "I-DATE": 4,
  "B-DURATION": 5, "I-DURATION": 6,
  "B-BUDGET": 7, "I-BUDGET": 8,
  "B-GROUP_SIZE": 9, "I-GROUP_SIZE": 10,
  "B-TRAVEL_TYPE": 11, "I-TRAVEL_TYPE": 12,
  "B-ACTIVITY": 13, "I-ACTIVITY": 14
}
```

# APPENDIX B — FEASIBILITY XGBOOST FEATURE ORDER (INFERENCE)

```python
FEATURE_COLS = [
    "duration_days",
    "group_size",
    "budget_usd",
    "avg_daily_cost_usd",
    "estimated_total_cost",
    "budget_ratio",
    "location_tier",
    "travel_type_encoded",
    "is_peak_season",
]
```

Pass as single row: `model.predict([feature_list])` then `le.inverse_transform(pred)`.

# APPENDIX C — SYNTHETIC NER PIPELINE CLI

```bash
python run_pipeline.py                    # full run
python run_pipeline.py --n 5000           # custom size
python run_pipeline.py --no-public        # synthetic only
python run_pipeline.py --validate-only    # BIO self-tests
python run_pipeline.py --out data/my_dataset
```

# APPENDIX D — FEASIBILITY DATA CLI

```bash
python -m feasibility_model.data_generator.run --mode validate --n 250
python -m feasibility_model.data_generator.run --mode final --n 6000
python -m feasibility_model.data_generator.process_real_data
```

---

**END OF ML_PROJECT_MEMORY_FULL.md**

*This document is the authoritative ML memory for the AI Travel Planner graduation project. Update it when major ML decisions, datasets, or models change.*
