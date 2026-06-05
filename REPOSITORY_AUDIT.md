# REPOSITORY AUDIT

This document contains a comprehensive audit of all files and folders in the repository to evaluate their purpose, importance, dependency relations, requirements for reproducibility, and whether they should be included in the final GitHub repository.

## Root Directory

### 1. `ai_travel_planner_full_project_context_and_architecture.md`
- **Purpose**: Defines the initial full project context, architecture, model choices, and planning strategy.
- **Importance**: High. Crucial for understanding the original scope and goals.
- **Dependencies**: None.
- **Required for Reproducibility**: No (Documentation).
- **Include in GitHub**: Yes. Provides valuable architectural context.

### 2. `ML_PROJECT_MEMORY_FULL.md`
- **Purpose**: The definitive permanent memory document containing the chronological history, engineering log, decisions made, bug fixes, pipeline specifics, and architecture.
- **Importance**: Critical. The most important documentation of the ML phase.
- **Dependencies**: None.
- **Required for Reproducibility**: No (Documentation).
- **Include in GitHub**: Yes. Required for any future ML engineer taking over.

### 3. `generate_reports.py`
- **Purpose**: Python script generating final evaluation metrics, test outputs, and PNG figures.
- **Importance**: Medium.
- **Dependencies**: Depends on test outputs or model metrics.
- **Required for Reproducibility**: Yes, for reproducing the project's analytical figures.
- **Include in GitHub**: Yes.

### 4. `run_pipeline.py`
- **Purpose**: Orchestrates the NER synthetic data generation, augmentation, merging, and validation.
- **Importance**: Critical.
- **Dependencies**: `core/` module.
- **Required for Reproducibility**: Yes. Necessary to regenerate the NER dataset.
- **Include in GitHub**: Yes.

## `backend/` Folder

### 5. `backend/entity_handler.py`
- **Purpose**: The core bridge between the NER model output and the Feasibility XGBoost model. Converts NER dicts to the 9 features and diagnostic tags.
- **Importance**: Critical.
- **Dependencies**: `feasibility_model/core/knowledge_base.py`.
- **Required for Reproducibility**: Yes (Inference pipeline).
- **Include in GitHub**: Yes.

## `core/` Folder (NER Pipeline)

### 6. `core/*.py`
Includes `augmentor.py`, `bio_labeler.py`, `config.py`, `export.py`, `generator.py`, `public_datasets.py`, `schema.py`, `templates.py`, `validator.py`, `xlm_preprocessor.py`.
- **Purpose**: Comprises the entire NER dataset generation, evaluation, tokenization, and schema control system.
- **Importance**: Critical.
- **Dependencies**: Various inter-dependencies within `core/`.
- **Required for Reproducibility**: Yes.
- **Include in GitHub**: Yes.

## `data/` Folder

### 7. `data/final_merged_dataset/`
Contains `dataset_summary.json`, `label_map.json`, `README.md`, `test.csv`, `test.jsonl`, `train.csv`, `train.jsonl`, `validation.csv`, `validation.jsonl`, `validation_report.json`.
- **Purpose**: The generated datasets for the NER training. 
- **Importance**: High.
- **Dependencies**: Output of `run_pipeline.py`.
- **Required for Reproducibility**: Datasets can be reproduced via script, but maintaining a snapshot is recommended.
- **Include in GitHub**: `jsonl` or `csv` files may be large. Include metadata (`json`, `md`) and potentially the data if size allows, otherwise recommend generating it dynamically or hosting on HF.

## `feasibility_model/` Folder

### 8. `feasibility_model/train-feasibility-model.ipynb`
- **Purpose**: Jupyter notebook to train the XGBoost feasibility classifier.
- **Importance**: High.
- **Dependencies**: Requires generated datasets from `feasibility_model/data/`.
- **Required for Reproducibility**: Yes.
- **Include in GitHub**: Yes.

### 9. `feasibility_model/core/`
Includes `feature_extractor.py`, `knowledge_base.py`.
- **Purpose**: Extracts the 22 research features and handles the cost tiers mapping constraint engine. 
- **Importance**: Critical.
- **Required for Reproducibility**: Yes.
- **Include in GitHub**: Yes.

### 10. `feasibility_model/data/` & `data_generator/`
Includes raw hotel datasets, generator scripts (`exporter.py`, `generator.py`, `labels.py`, `process_real_data.py`, `run.py`, `slots.py`), and the `final_dataset/` outputs.
- **Purpose**: Scripts for generating the synthetic feasibility data and merging it with the hotel bookings constraints.
- **Importance**: High.
- **Required for Reproducibility**: Yes (The generator scripts).
- **Include in GitHub**: Yes for the generator scripts. The raw CSV hotel files should be included if they are small enough, otherwise referenced externally.

### 11. `feasibility_model/Outputs/`
Includes PNG figures, `.pkl` models (`feasibility_model.pkl`, `label_encoder.pkl`), and metrics JSON.
- **Purpose**: Training artifacts and export.
- **Importance**: High (the `.pkl` files are required for deployment).
- **Required for Reproducibility**: The code to generate them is required; the files themselves are deployment artifacts.
- **Include in GitHub**: Include metrics and `.pkl` files if under Git LFS limits.

## `Outputs/` Folder (NER Artifacts)

### 12. `Outputs/train-final-ner-model.ipynb`
- **Purpose**: The final Kaggle training notebook for XLM-RoBERTa.
- **Importance**: Critical.
- **Required for Reproducibility**: Yes.
- **Include in GitHub**: Yes.

### 13. `Outputs/figures/` & `Outputs/reports/`
Includes loss maps, confusion matrices, F1 metric graphs, and CSVs.
- **Purpose**: Model evaluation context.
- **Importance**: Medium.
- **Required for Reproducibility**: No.
- **Include in GitHub**: Yes, figures are useful for README documentation.

### 14. `Outputs/ner_model_final/`
Includes the HuggingFace local export: `config.json`, tokenizer configs, tokenizers, `usage_example.py`. (Model weights omitted or tracked via HuggingFace).
- **Purpose**: Local representation of the fine-tuned NER model.
- **Importance**: High.
- **Required for Reproducibility**: No, can be pulled from HF Hub.
- **Include in GitHub**: Include the configuration JSONs and `usage_example.py`, but exclude the large bin/safetensors files to avoid git bloating.
