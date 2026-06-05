# AI Travel Planner: Intelligent Itinerary Generation System

## Overview

The **AI Travel Planner** is an advanced, modular machine learning system designed to act as an intelligent travel assistant. The system processes a user's natural-language travel request, extracts structured constraints, judges the feasibility of the trip, enriches the data via real-world APIs, and eventually generates a highly personalized travel itinerary. 

This repository houses the core AI/ML pipeline for the project, primarily focusing on Natural Language Processing (NLP) models, synthetic data generation, and the feasibility classification engine.

## AI Architecture

The system is constructed as a pipeline to maximize modularity, interpretability, and performance rather than attempting to rely entirely on a single generative Large Language Model (LLM) which is prone to hallucination.

1. **Language Detection & Translation:** Accepts Arabic or English. Non-English input is passed via a translation layer (MarianMT/NLLB) for processing.
2. **Named Entity Recognition (NER):** Extracts structured travel entities (Location, Date, Duration, Budget, Group Size, Travel Type, Activity) directly from the user's free-text request.
3. **Feasibility Engine:** Assesses the extracted constraints (e.g., comparing user budget against estimated destination tiers) using a classification model backed by rules. Deflects unrealistic requests.
4. **Backend API Integration:** Retrieves real-time data from OpenTripMap, OpenWeather, and ExchangeRate APIs based on valid requests.
5. **LLM Generation:** Supplies a heavily structured prompt containing the API data and NER constraints to LLaMA 3 (8B) to output the final day-by-day prose itinerary.

## Dataset

Because the required domain-specific data did not exist in a single open-source dataset, the training pipelines orchestrate multiple sources:

* **Synthetic Data Generation:** A deterministic template-based generation suite producing thousands of robust samples mapping to the project's exact required BIO schemas.
* **ATIS Dataset Integration:** Public flight intent data providing realistic date and geographic colloquialisms.
* **Feature Extraction & Labeling:** Feasibility modeling dynamically combines data from the *Hotel Booking Demand* database and rule-based cost boundaries.

Over 19,000 highly clean, BIO-formatted records drive the NER engine.

## Models

### 1. Named Entity Recognition (NER)
* **Model Choice:** `XLM-RoBERTa-Base`
* **Why Selected:** Excellent multilingual token-classification baseline. Offers the perfect balance of compute requirements and high-accuracy F1 limits compared to manual prompt extraction.
* **Task:** Extracting spans for standard travel constraints using a 15-label BIO tag schema.

### 2. Feasibility Model
* **Model Choice:** `XGBoost Classifier`
* **Why Selected:** Fast tabular inference. Calculates trip realism based on 9 core diagnostic features parsed from the NER stage. Explains *why* a budget isn't sufficient or a duration is mismatched.

## Training Results

### NER Model (XLM-RoBERTa)
* **Accuracy:** 99.91%
* **Overall F1 Score:** 0.9978
* **Per-Entity Metrics:** Maintains >99% F1 stability across all location, date, and core metrics.

### Feasibility Classification
* **Accuracy:** 82.47%
* **Macro F1 Score:** 79.17%
* Classifies smoothly between **Feasible**, **Partial**, and **Infeasible**.

## Repository Structure

```text
├── backend/                  # NLP to feasibility bridge and constraint parsers
├── core/                     # NER Synthetic dataset generation pipeline & processors 
├── data/                     # Generated BIO text data (Train/Test/Val splits)
├── feasibility_model/        # Feasibility generation, ML mapping, and XGBoost training
│   ├── core/                 # Rule engine & tabular feature extractor
│   ├── data_generator/       # Real-world data blending and stratification scripts
│   └── Outputs/              # Metrics, Encoders, Pickles
├── Outputs/                  # Hosted NER test results, model configs, graphs, and checkpoints
├── README.md                 # Project Overview 
├── run_pipeline.py           # Command-line entry point to regenerate datasets
└── train-final-ner-model.ipynb # Core fine-tuning script notebook
```

## Reproducibility

### Generating Data
You can rebuild the entire NER evaluation suite manually without downloading fixed splits:
```bash
python run_pipeline.py
```

### Re-Training Models 
1. The NER model can be reproduced by uploading the output of `run_pipeline.py` and running `Outputs/train-final-ner-model.ipynb` (e.g. in Kaggle or Colab).
2. The Feasibility engine's data must be regenerated via `python -m feasibility_model.data_generator.run` returning tabular assets, and then applying `feasibility_model/train-feasibility-model.ipynb`.

### Inference 
See `Outputs/ner_model_final/usage_example.py` for connecting HuggingFace Transformers pipelines against the trained artifacts. Note: ensure you are passing the dictionary output straight into `backend/entity_handler.py`.

## Future Integration

The AI output (represented via `entity_handler.py`) outputs structured JSON. 
Backend integrations (e.g., Node.js or FastAPI) are slated to consume this output, dispatch parallel asynchronous calls to destination APIs, format an engineered payload, and request completions from LLaMA 3. 

The models provide explicit decoupled diagnostic signals ensuring UI frameworks can prompt users for more money, more time, or different locations without blindly depending on LLM conversational logic.
