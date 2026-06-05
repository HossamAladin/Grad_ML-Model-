# AI Travel Planner: Intelligent Itinerary Generation System

## Overview

The **AI Travel Planner** is an advanced, modular machine learning system designed to act as an intelligent travel assistant. The system processes a user's natural-language travel request, extracts structured constraints, judges the feasibility of the trip, enriches the data via real-world APIs, and eventually generates a highly personalized travel itinerary. 

This repository houses the core AI/ML pipeline for the project, focusing on Natural Language Processing (NLP) models, synthetic data generation, and the feasibility classification engine.

---

## AI Architecture

The system is constructed as a pipeline to maximize modularity, interpretability, and performance rather than attempting to rely entirely on a single generative Large Language Model (LLM) which is prone to hallucination.

```
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│       User Input       │ ───> │    NER (XLM-RoBERTa)   │ ───> │  entity_handler.py     │
│   "trip to Paris..."   │      │   Extract constraints  │      │  Parse spans to float  │
└────────────────────────┘      └────────────────────────┘      └───────────┬────────────┘
                                                                            │
                                                                            ▼
┌────────────────────────┐      ┌────────────────────────┐      ┌────────────────────────┐
│     Itinerary (LLM)    │ <─── │   External APIs (FX)   │ <─── │  Feasibility (XGBoost) │
│    Final plan prose    │      │  Enrich location data  │      │  Assess trip realism   │
└────────────────────────┘      └────────────────────────┘      └────────────────────────┘
```

1. **Language Detection & Translation:** Accepts Arabic or English. Non-English input is passed via a translation layer (MarianMT/NLLB) for processing.
2. **Named Entity Recognition (NER):** Extracts structured travel entities (Location, Date, Duration, Budget, Group Size, Travel Type, Activity) directly from the user's free-text request.
3. **Feasibility Engine:** Assesses the extracted constraints (e.g., comparing user budget against estimated destination tiers) using a classification model backed by rules. Deflects unrealistic requests.
4. **Backend API Integration:** Retrieves real-time data from OpenTripMap, OpenWeather, and ExchangeRate APIs based on valid requests.
5. **LLM Generation:** Supplies a heavily structured prompt containing the API data and NER constraints to LLaMA 3 (8B) to output the final day-by-day prose itinerary.

---

## Repository Structure & File Mapping

Below is a complete guide to all directories and files in this codebase, explaining their purpose, how they relate to the overall pipeline, and where to find them.

```text
.
├── backend/
│   └── entity_handler.py                # NLP-to-Feasibility Bridge
├── core/                                # NER Synthetic Generation Module
│   ├── __init__.py                      # Package Initialization
│   ├── augmentor.py                     # Paraphrase & Balance Augmentation
│   ├── bio_labeler.py                   # BIO Tag Schema Source of Truth
│   ├── config.py                        # Pipeline Hyperparameters
│   ├── export.py                        # Dataset Exporter (CSV/JSONL/HF)
│   ├── generator.py                     # Synthetic Text Generator & Noise Injector
│   ├── public_datasets.py               # ATIS & Public Dataset Integrator
│   ├── schema.py                        # Vocabulary & Domain Profiles
│   ├── templates.py                     # 323 Natural-Language Templates
│   ├── validator.py                     # Deduplication & BIO Validator
│   └── xlm_preprocessor.py              # Subword Tokenization & Masking
├── data/
│   └── final_merged_dataset/            # Generated NER training datasets
│       ├── test.{csv,jsonl}
│       ├── train.{csv,jsonl}
│       ├── validation.{csv,jsonl}
│       ├── dataset_summary.json         # Entity distribution statistics
│       ├── label_map.json               # BIO label index dictionary
│       ├── validation_report.json       # Structural validation gate status
│       └── README.md                    # Hugging Face Dataset Card
├── feasibility_model/                   # Feasibility Engine Module
│   ├── core/                            # Core Feature Extraction
│   │   ├── __init__.py
│   │   ├── feature_extractor.py         # Parses text entities into tabular numbers
│   │   └── knowledge_base.py            # Mappings for 126 cities, costs, & seasons
│   ├── data_generator/                  # Synthetic trip generator & real data merger
│   │   ├── __init__.py
│   │   ├── exporter.py                  # Exports tabular CSV splits
│   │   ├── generator.py                 # Rules-based synthetic feasibility sample generator
│   │   ├── labels.py                    # Soft/Hard diagnostic tags & flags rules
│   │   ├── process_real_data.py         # Blends synthetic data with Hotel datasets
│   │   ├── run.py                       # Feasibility dataset pipeline CLI runner
│   │   └── slots.py                     # Random parameter sampling utils
│   ├── data/                            # Raw Kaggle inputs and generated splits
│   │   ├── final_dataset/               # Feasibility model training splits
│   │   │   ├── {train,validation,test}.csv
│   │   │   └── dataset_summary.json     # Class balance statistics
│   │   ├── Hotel Reservations.csv       # Raw Kaggle reservation database (Gitignored)
│   │   └── hotel_bookings.csv           # Raw Kaggle hotel booking database (Gitignored)
│   └── Outputs/                         # Feasibility XGBoost output artifacts
│       ├── feasibility_model.pkl        # Serialized XGBoost model
│       ├── label_encoder.pkl            # Target class encoder
│       ├── evaluation_metrics.json      # Model metrics (accuracy, F1, logloss)
│       └── *.png                        # Visualizations (feature importance, ROC, etc.)
├── Outputs/                             # NER Model Outputs & Metrics
│   ├── figures/                         # Train/Val loss maps and confusion matrices
│   ├── reports/                         # Precision, recall, and seqeval tables
│   ├── ner_model_final/                 # Hugging Face production weights and tokenizer
│   │   ├── config.json                  # Model settings and label mapping
│   │   ├── tokenizer.json               # SentencePiece subword tokenizer vocab
│   │   ├── usage_example.py             # Inference pipeline script
│   │   └── ...
│   └── train-final-ner-model.ipynb      # NER model Kaggle training notebook
├── ML_PROJECT_MEMORY_FULL.md            # Comprehensive permanent engineering history document
├── ai_travel_planner_full_project_context_and_architecture.md # Original design document
├── generate_reports.py                  # Evaluation script for generating reports & figures
├── run_pipeline.py                      # Main entrypoint script for the NER data pipeline
└── README.md                            # You are here (codebase documentation)
```

---

## Detailed Directory & File Breakdown

### 1. Backend Bridge (`backend/`)
* **[entity_handler.py](./backend/entity_handler.py)**: The critical connector between the NLP NER model and the tabular Feasibility classifier. It consumes raw entity span dictionary predictions from the NER inference pipeline, normalizes and parses the text into numeric values (e.g., extracting date ranges, parsing budgets in various currencies, counting group sizes), constructs the 9-feature tabular vector, runs XGBoost inference, and yields the final diagnostic tags (`season_mismatch`, `budget_too_low`, etc.) alongside a user-facing explanation.

### 2. NER Dataset Generation Pipeline (`core/` & `run_pipeline.py`)
This module builds and structures the English-only dataset used to fine-tune the XLM-RoBERTa token classification model.
* **[run_pipeline.py](./run_pipeline.py)**: Orchestrates the generation pipeline sequentially. Runs self-tests, executes the synthetic generator, boosts minority classes, loads and translates public datasets, verifies syntax, and exports files.
* **[core/bio_labeler.py](./core/bio_labeler.py)**: Single source of truth for the BIO token-tagging schema. Converts token text indexes into `B-` and `I-` labels across 7 entity types (`LOCATION`, `DATE`, `DURATION`, `BUDGET`, `GROUP_SIZE`, `TRAVEL_TYPE`, `ACTIVITY`) resulting in 15 distinct outputs.
* **[core/templates.py](./core/templates.py)**: Holds 323 sentence templates categorized into 12 grammatical families (e.g. conversational, budget-led, casual) that represent real-user phrasings.
* **[core/schema.py](./core/schema.py)**: Defines vocabulary banks (126 destinations, activities, group sizes, etc.) and sets up 19 **Domain Profiles** (e.g. "honeymoon", "backpacker") that introduce vocabulary bias (e.g. matching luxury hotels with high budgets) to reflect logical travel intents.
* **[core/generator.py](./core/generator.py)**: Merges templates and schemas to build synthetic queries. Annotates tokens under BIO format and applies post-labeling noise injection (e.g., spelling errors, lowercase operations) to enhance model robustness.
* **[core/augmentor.py](./core/augmentor.py)**: Performs synonym-based text paraphrasing and triggers minority-class balance boosting if any entity falls below the target threshold.
* **[core/public_datasets.py](./core/public_datasets.py)**: Integrates the Hugging Face `tuetschek/atis` dataset. Re-maps ATIS flight slot annotations (like `fromloc.city_name` and `depart_date.month_name`) into the standardized project schema.
* **[core/validator.py](./core/validator.py)**: Quality control check. Excludes exact duplicates, filters out near-duplicates (using 3-gram Jaccard similarity threshold of 0.85), validates BIO transition logic, and performs stratified splitting.
* **[core/xlm_preprocessor.py](./core/xlm_preprocessor.py)**: Converts word-level tokens into subwords compatible with XLM-RoBERTa. Maps continuation subtokens and special tokens to `-100` to mask them from the loss calculation.
* **[core/config.py](./core/config.py)**: Manages hyperparameters for the generation run, including noise rates, split sizes, and public dataset caps.

### 3. Feasibility Classification Engine (`feasibility_model/`)
This module evaluates whether a plan is realistic given constraints.
* **[feasibility_model/train-feasibility-model.ipynb](./feasibility_model/train-feasibility-model.ipynb)**: Jupyter notebook used on Kaggle to load, analyze, train, hyperparameter-tune, and evaluate the final XGBoost classifier.
* **[feasibility_model/core/knowledge_base.py](./feasibility_model/core/knowledge_base.py)**: A database mapping 126 cities/countries to cost tiers (1 to 5), min/max trip durations, best season months, and valid local activities.
* **[feasibility_model/core/feature_extractor.py](./feasibility_model/core/feature_extractor.py)**: Maps structured entity spans into 22 features (like budget ratios and seasonal indices) to perform rules-based evaluations.
* **[feasibility_model/data_generator/labels.py](./feasibility_model/data_generator/labels.py)**: Core rule engine that evaluates hard and soft constraint tags (e.g., `budget_too_low`, `season_mismatch`). Combines them to derive the target labels: **Feasible** (0), **Partial** (1), or **Infeasible** (2).
* **[feasibility_model/data_generator/generator.py](./feasibility_model/data_generator/generator.py)**: Synthesizes complete trip configs, dynamically injecting single violations to ensure even training distribution of diagnostic tags.
* **[feasibility_model/data_generator/process_real_data.py](./feasibility_model/data_generator/process_real_data.py)**: Cleans and parses two public Kaggle datasets (*Hotel Booking Demand* and *Hotel Reservations*). Normalizes booking costs and stay lengths, generates multi-class labeled variants, and merges them with synthetic samples to build a 19,800-record dataset.
* **[feasibility_model/data_generator/run.py](./feasibility_model/data_generator/run.py)**: Command-line orchestration file that builds, merges, and exports the final feasibility datasets.

### 4. Historical Documentation (`ML_PROJECT_MEMORY_FULL.md`)
* **[ML_PROJECT_MEMORY_FULL.md](./ML_PROJECT_MEMORY_FULL.md)**: The permanent memory document of the project's ML phase. Contains the complete chronological history of model decisions, exact bug fixes, training parameters, evaluation reports, and failure mitigation strategies. 

---

## Reproducibility & Pipeline Workflow

### 1. NER Model Re-Creation
To regenerate the NER dataset, train the model, and evaluate performance:
```bash
# Step 1: Re-build the 19k NER CSV/JSONL datasets
python run_pipeline.py

# Step 2: Upload outputs to Kaggle/Colab and execute the training notebook
# Found at: Outputs/train-final-ner-model.ipynb
```

### 2. Feasibility Model Re-Creation
To regenerate the feasibility dataset and re-train the XGBoost classifier:
```bash
# Step 1: Generate the tabular training datasets
python -m feasibility_model.data_generator.run

# Step 2: Run the training notebook to export the model pickle
# Found at: feasibility_model/train-feasibility-model.ipynb
```

### 3. Verification & Metrics
Run the reporting suite to verify metrics and generate plots locally:
```bash
python generate_reports.py
```
This updates visual and statistical metrics inside [Outputs/reports/](./Outputs/reports/) and [Outputs/figures/](./Outputs/figures/).

---

## Model Evaluation Highlights

### XLM-RoBERTa NER Test Set Results
* **Accuracy:** 99.91% · **Overall F1-Score:** 0.9978
* **Per-Entity Metrics:**
  * `LOCATION`: 0.9984 F1 (Support: 2,255)
  * `BUDGET`: 1.0000 F1 (Support: 585)
  * `DATE`: 0.9959 F1 (Support: 615)
  * `DURATION`: 0.9980 F1 (Support: 749)

### Feasibility XGBoost Results
* **Accuracy:** 82.47% · **Macro F1-Score:** 79.17%
* **Classification Behavior:** Calibrated class boundaries separating feasible, partial (soft warnings), and hard infeasible request types.
