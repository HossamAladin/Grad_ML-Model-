# AI Travel Planner — Full Project Context & Architecture

## Project Overview

This project is an AI-powered Travel Planning Assistant.

The system takes a user's natural language travel request and generates a personalized travel itinerary.

Example input:

```text
"I want a 10-day budget trip across Italy focused on history and food."
```

The system should:

1. Understand the user's free-text request.
2. Extract structured travel information.
3. Check whether the trip is feasible.
4. Retrieve real-world travel data from APIs.
5. Generate a personalized itinerary.
6. Support English now and Arabic later.

---

# Main System Idea

The system is NOT a single model.

It is composed of:

1. NER model (information extraction)
2. Feasibility classification model
3. Translation layer (Arabic ↔ English)
4. External travel APIs
5. LLM for itinerary generation
6. Backend orchestration pipeline

---

# Final Architecture Decision

The final architecture chosen is:

```text
User Input
     ↓
Language Detection
     ↓
Arabic → English Translation (optional)
     ↓
NER Model (XLM-RoBERTa)
     ↓
Extract Structured Entities
     ↓
Feasibility Model
     ↓
If feasible → continue
If not feasible → suggest alternatives
     ↓
Backend API Calls
(OpenTripMap + OpenWeather + ExchangeRate)
     ↓
Structured Travel Data
     ↓
LLM (LLaMA 3 8B)
     ↓
Generate Travel Itinerary
     ↓
English → Arabic Translation (optional)
     ↓
Final Response to User
```

---

# Why This Architecture Was Chosen

The system separates:

- information extraction
- feasibility analysis
- data retrieval
- natural language generation

This improves:

- modularity
- accuracy
- scalability
- maintainability
- explainability

This is also similar to real production AI systems.

---

# Models Chosen

## 1. NER Model

### Final Choice

Model:

```text
XLM-RoBERTa-Base
```

### Purpose

Extract entities from user text.

Example:

Input:

```text
"Plan a 4 day trip to Paris for two people with a budget of 1200 dollars and I want museums."
```

Output:

```text
LOCATION = Paris
DURATION = 4 days
GROUP_SIZE = 2
BUDGET = 1200 USD
ACTIVITY = museums
```

---

## Why XLM-RoBERTa Was Chosen

### Reasons

1. Excellent performance on NER tasks.
2. Multilingual support.
3. Good balance between performance and GPU requirements.
4. Works well on Kaggle and Google Colab.
5. Future-ready for Arabic support.
6. Transformer-based architecture.
7. Strong HuggingFace ecosystem support.

---

## Why NOT Use GPT/LLaMA for NER

The NER task is:

- structured extraction
- classification
- token labeling

Encoder models like XLM-RoBERTa are better suited for this than generative LLMs.

LLMs are more expensive and unnecessary for token classification.

---

# 2. Feasibility Model

## Purpose

Check whether the user's request is realistic.

Examples:

### Example 1

Input:

```text
Paris trip for 5 days with 50 dollars
```

Output:

```text
NOT FEASIBLE
```

### Example 2

Input:

```text
Rome trip for 4 days with 2000 dollars
```

Output:

```text
FEASIBLE
```

---

## Final Decision

The feasibility model will be:

```text
Classification model
```

Possible implementation:

- RoBERTa classifier
- XLM-RoBERTa classifier
- Logistic Regression
- XGBoost
- Hybrid rule-based + ML

---

## Current Preferred Approach

Use:

```text
XLM-RoBERTa or lightweight classifier
```

with:

- rule-based cost estimation
- ML classification

---

## Features Used by Feasibility Model

The feasibility model uses:

```text
location
duration
budget
group_size
travel_type
```

Example logic:

```text
estimated_trip_cost = duration × average_daily_cost × group_size
```

If:

```text
budget < estimated_trip_cost
```

Then:

```text
NOT FEASIBLE
```

---

# 3. LLM Model

## Final Choice

Model:

```text
LLaMA 3 8B
```

---

## Purpose

Generate the final itinerary.

The LLM does NOT extract entities.

The LLM receives structured data from:

- NER model
- APIs
- backend

Then generates natural language output.

---

## Example LLM Input

```text
Location: Paris
Duration: 4 days
Budget: 1200 USD
Activities: museums
Weather: 18°C
Attractions: Eiffel Tower, Louvre Museum
```

---

## Example LLM Output

```text
Day 1: Visit Eiffel Tower and Seine river cruise.
Day 2: Explore Louvre Museum.
Day 3: Visit Montmartre and Notre Dame.
Day 4: Shopping and local cafes.
```

---

# Why LLaMA 3 8B Was Chosen

### Reasons

1. Strong open-source LLM.
2. Free.
3. Good instruction-following.
4. Can run on Colab/Kaggle.
5. Easier than training a model from scratch.
6. Good generation quality.
7. Realistic for a graduation project timeline.

---

# Why NOT Train an LLM From Scratch

Training from scratch requires:

- massive datasets
- expensive GPUs
- huge compute power
- long training times

Instead:

The project will:

- use pretrained LLaMA 3
- use prompt engineering
- optionally use LoRA fine-tuning later

---

# Arabic Language Support

## Final Decision

The main system will be trained in English only.

Arabic support will be added through translation.

---

## Arabic Processing Pipeline

```text
Arabic Input
     ↓
Arabic → English Translation
     ↓
Main AI Pipeline
     ↓
English Output
     ↓
English → Arabic Translation
     ↓
Arabic Response
```

---

# Translation Models Considered

Options discussed:

1. Helsinki-NLP MarianMT
2. NLLB-200
3. Google Translation API

---

## Final Preferred Translation Approach

Use:

```text
MarianMT or NLLB
```

because:

- free
- pretrained
- easy integration
- no additional training needed

---

# APIs Chosen

The models do NOT contain live travel information.

External APIs provide real-world data.

---

# 1. Attractions API

## Final Choice

```text
OpenTripMap API
```

### Purpose

Retrieve:

- tourist attractions
- monuments
- museums
- hotels
- coordinates

---

## Why It Was Chosen

1. Free tier.
2. No credit card required.
3. Easy integration.
4. Large travel database.

---

# 2. Weather API

## Final Choice

```text
OpenWeather API
```

### Purpose

Retrieve:

- current weather
- temperature
- forecast
- rain probability

---

## Why It Was Chosen

1. Free tier.
2. Easy API.
3. Good documentation.
4. No credit card required.

---

# 3. Currency API

## Final Choice

```text
ExchangeRate API
```

### Purpose

Retrieve:

- currency conversion
- exchange rates

---

## Why It Was Chosen

1. Free tier.
2. Lightweight.
3. Easy integration.

---

# APIs NOT Chosen

## Google Places API

Was considered.

Reasons it was NOT preferred:

- requires billing setup
- requires credit card
- can become expensive

OpenTripMap was chosen instead.

---

# NER Labels

## Final Entity Schema

The NER model will extract:

```text
LOCATION
DATE
DURATION
BUDGET
GROUP_SIZE
TRAVEL_TYPE
ACTIVITY
```

---

# BIO Label Format

The training format will use:

```text
B-ENTITY
I-ENTITY
O
```

Example:

Sentence:

```text
I want a 5 day trip to Paris with 1000 dollars
```

Tokens:

```text
[I, want, a, 5, day, trip, to, Paris, with, 1000, dollars]
```

Labels:

```text
O
O
O
B-DURATION
I-DURATION
O
O
B-LOCATION
O
B-BUDGET
I-BUDGET
```

---

# Datasets Chosen for NER Training

## Final Datasets

### 1. SNIPS Built-in Intents Dataset

Purpose:

- natural user-style queries
- assistant-style text
- good entity patterns

Role in project:

Helps model understand natural travel requests.

---

### 2. ATIS Dataset

Purpose:

- travel and flight queries
- dates
- locations
- structured NER

Role in project:

Provides travel-related entity extraction.

---

### 3. MultiNERD Dataset

Purpose:

- improve general NER capability
- improve robustness
- improve location detection

Role in project:

Generalization and stronger entity understanding.

---

# Important Dataset Notes

The datasets do NOT directly match project labels.

Therefore:

The preprocessing pipeline must:

1. load datasets
2. tokenize data
3. map labels into project schema
4. convert to BIO format
5. merge datasets
6. shuffle final dataset

---

# Dataset Merge Strategy

## Step 1

Load datasets.

---

## Step 2

Map labels.

Example:

```text
city_name → LOCATION
money → BUDGET
```

---

## Step 3

Normalize format.

Final dataset format:

```json
{
  "tokens": [...],
  "ner_tags": [...]
}
```

---

## Step 4

Merge datasets.

---

## Step 5

Shuffle final dataset.

---

# Custom Synthetic Dataset

## Important Decision

The project MUST include custom synthetic travel examples.

Reason:

Public datasets do not sufficiently cover:

- cheap trip
- luxury trip
- romantic vacation
- food tourism
- family vacation
- adventure travel

---

## Examples

```text
"I want a cheap 3 day trip to Rome"
"Plan a luxury vacation in Dubai for 2 people"
"7 day food trip in Italy with 1500 dollars"
```

These examples will be manually labeled.

---

# Training Platforms

## Final Platforms

1. Google Colab
2. Kaggle

---

# Why These Platforms Were Chosen

1. Free GPU access.
2. Easy HuggingFace integration.
3. Simple notebook workflow.
4. Suitable for graduation projects.

---

# HuggingFace Usage

The datasets will be loaded programmatically.

Example:

```python
from datasets import load_dataset

atis = load_dataset("atis")
snips = load_dataset("snips_built_in_intents")
```

---

# Project Folder Structure

```text
AI-Travel-Planner/
│
├── models/
│   ├── ner_model/
│   │   ├── training.py
│   │   ├── inference.py
│   │   └── config.yaml
│   │
│   └── llm/
│       ├── prompt_template.txt
│       └── generator.py
│
├── datasets/
│   ├── ner_dataset/
│   └── processed_data/
│
├── api_services/
│   ├── attractions_api.py
│   ├── weather_api.py
│   └── currency_api.py
│
├── translation/
│   ├── arabic_to_english.py
│   └── english_to_arabic.py
│
├── backend/
│   ├── pipeline.py
│   ├── entity_handler.py
│   └── itinerary_builder.py
│
├── interface/
│   ├── app.py
│   └── chatbot.py
│
├── experiments/
│   ├── ner_training_notebook.ipynb
│   └── evaluation.ipynb
│
├── utils/
│   ├── config.py
│   └── helpers.py
│
└── README.md
```

---

# Backend Responsibilities

The backend is responsible for:

1. connecting models
2. handling API calls
3. routing data between components
4. orchestrating the pipeline
5. generating final responses

---

# Backend Pipeline Example

```python
def process_user_request(text):

    text = translate_if_needed(text)

    entities = ner_model.extract(text)

    feasibility = feasibility_model.predict(entities)

    if feasibility == "NOT_FEASIBLE":
        return suggest_alternative()

    attractions = get_places(entities["location"])

    weather = get_weather(entities["location"])

    currency = convert_currency(entities["budget"])

    itinerary = generate_itinerary(
        entities,
        attractions,
        weather,
        currency
    )

    return itinerary
```

---

# Prompt Engineering Strategy

The LLM will use structured prompts.

Example:

```text
You are an AI travel assistant.

Location: Paris
Duration: 4 days
Budget: 1200 USD
Activities: museums
Weather: 18°C
Attractions: Eiffel Tower, Louvre Museum

Generate a detailed travel itinerary.
```

---

# Metrics for Evaluation

## NER Model

Metrics:

- Precision
- Recall
- F1 Score

---

## Feasibility Model

Metrics:

- Accuracy
- Precision
- Recall
- F1 Score

---

# Development Timeline

## Month 1

Tasks:

- collect datasets
- preprocess data
- train NER model
- evaluate NER model

---

## Month 2

Tasks:

- build feasibility model
- integrate APIs
- backend integration

---

## Month 3

Tasks:

- integrate LLaMA 3
- prompt engineering
- end-to-end testing
- frontend/backend integration
- final polishing

---

# Important Technical Decisions Made

## Decision 1

English-first training.

Arabic support later using translation.

---

## Decision 2

Separate NER from LLM.

Reason:

- more accurate
- easier debugging
- cleaner architecture

---

## Decision 3

Use APIs instead of storing all travel data locally.

Reason:

- real-time information
- lighter system
- easier updates

---

## Decision 4

Use open-source models.

Reason:

- free
- suitable for academic use
- easier deployment

---

# AI Development Focus (Primary Responsibility)

After understanding the full project architecture and context, the main focus should now be entirely on the AI/NLP side of the system.

This is the primary responsibility area.

The immediate AI objectives are:

1. Build and preprocess the NER datasets.
2. Convert datasets into the final BIO tagging format.
3. Merge datasets into a unified schema.
4. Add custom synthetic travel examples.
5. Train and evaluate the XLM-RoBERTa NER model.
6. Build the feasibility classification pipeline.
7. Prepare prompts and pipeline integration for LLaMA 3.
8. Connect extracted entities to backend API calls.
9. Validate end-to-end AI pipeline outputs.

---

# AI Responsibilities in Detail

## 1. Dataset Engineering

Tasks:

- load datasets
- preprocess text
- clean labels
- unify label schema
- tokenize data
- build BIO tags
- merge datasets
- shuffle and split datasets

Datasets currently selected:

- SNIPS
- ATIS
- MultiNERD
- custom synthetic travel dataset

---

## 2. NER Model Training

Model:

```text
XLM-RoBERTa-Base
```

Tasks:

- tokenizer setup
- token classification setup
- training loop
- validation
- evaluation
- checkpoint saving
- inference testing

Evaluation metrics:

- Precision
- Recall
- F1 Score

---

## 3. Feasibility Model

Tasks:

- create synthetic feasibility dataset
- define feasibility rules
- build classifier
- evaluate predictions
- integrate with extracted entities

Main goal:

Detect unrealistic travel requests.

---

## 4. Prompt Engineering for LLaMA 3

Tasks:

- create structured prompts
- inject API data into prompts
- test itinerary quality
- reduce hallucinations
- improve formatting consistency

---

## 5. AI Pipeline Integration

Tasks:

- connect NER outputs
- connect feasibility model
- structure API outputs
- prepare final LLM input
- validate complete AI pipeline

---

# Important Project Scope Clarification

The primary implementation responsibility is the AI system itself.

Frontend and backend teammates are responsible for:

- UI
- API endpoints
- database
- routing
- frontend rendering
- deployment integration

The AI responsibility focuses on:

- NLP
- ML models
- preprocessing
- inference
- pipeline logic
- AI outputs
- prompt engineering

---

# Current Project Status

Completed decisions:

- architecture chosen
- models chosen
- APIs chosen
- datasets chosen
- language strategy chosen
- training strategy chosen
- folder structure designed

Current implementation focus:

```text
NER dataset preprocessing and training
```

---

# Current Team Workflow and Deadline

## Current Situation

The project is currently in active implementation.

The immediate priority is:

```text
Finish the AI pipeline and core models.
```

The project must deliver a working milestone/version next week.

---

# Team Responsibilities

## AI/NLP Responsibilities

Current focus:

1. NER dataset preprocessing
2. NER model training
3. Feasibility model development
4. API integration support
5. AI pipeline integration
6. Prompt engineering for LLaMA 3

The AI side is the main current focus.

---

## Backend and Frontend Responsibilities

Backend and frontend development are being handled by teammates.

Their responsibilities include:

### Backend

- API endpoints
- database integration
- connecting models to frontend
- orchestrating requests
- authentication if needed

### Frontend

- UI/UX
- user input forms
- displaying itineraries
- chatbot or web interface
- user interaction flow

---

# Immediate Development Goal

The current short-term objective is:

```text
Deliver a working integrated prototype next week.
```

This means the priority is:

1. functional AI pipeline
2. working NER extraction
3. feasibility checking
4. API integration
5. basic itinerary generation

rather than perfect optimization.

---

# Current Main Technical Focus

The current implementation stage is:

```text
NER dataset preprocessing and NER model training.
```

This is the first critical AI milestone.

---

# Immediate Next Tasks

## High Priority

1. Load ATIS and SNIPS datasets.
2. Convert labels to project schema.
3. Build BIO formatted dataset.
4. Add synthetic travel examples.
5. Train XLM-RoBERTa.

---

# Final Project Summary

This project is an AI-powered travel planning system using:

- XLM-RoBERTa for NER
- Feasibility classification model
- LLaMA 3 for itinerary generation
- Translation models for Arabic support
- External travel APIs for real-world information
- Backend orchestration pipeline

The system combines:

- NLP
- Machine Learning
- LLMs
- API integration
- multilingual support
- structured information extraction
- itinerary generation

into a modular end-to-end AI system.

