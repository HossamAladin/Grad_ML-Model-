# REPOSITORY CLEANUP RECOMMENDATIONS

This document provides recommendations for organizing and cleaning the repository before its final preservation. 

**Note: No files have been deleted.** These are strictly recommendations.

## 1. Duplicate Dataset Formats
**Location:** `data/final_merged_dataset/`
* **Issue:** The NER dataset generation exports files in both `.csv` and `.jsonl` formats for every split (`train`, `test`, `validation`).
* **Recommendation:** Keep only one format (preferably `.jsonl` as it maps cleanly to HuggingFace `datasets` schemas). Remove the `.csv` versions to save disk space and reduce clutter.

## 2. Redundant Export Artifacts
**Location:** `Outputs/ner_model_final/` and `feasibility_model/Outputs/`
* **Issue:** Several models and heavy configuration elements sit locally mimicking paths that correspond to the HuggingFace Model Hub.
* **Recommendation:** Ensure large `.bin` or `.safetensors` files do not exist here (if they do, `.gitignore` them immediately). You only need the `config.json` and inference examples (`usage_example.py`).
* **Note on pickling:** Ensure `feasibility_model.pkl` is small enough for standard git tracking; if not, manage via Git LFS.

## 3. Visual Artifact Clutter
**Location:** `feasibility_model/Outputs/`
* **Issue:** Multiple standalone `.png` files representing feature distributions, heatmaps, and ROC curves are dropped in root-like output folders.
* **Recommendation:** Move all visualization artifacts (`*.png`) into a dedicated `feasibility_model/Outputs/figures/` sub-folder to match the structure already present in the NER output scope (`Outputs/figures/`).

## 4. Heavy Raw Data Dependencies
**Location:** `feasibility_model/data/`
* **Issue:** The external CSV files (`hotel_bookings.csv` and `Hotel Reservations.csv`) are raw historical tracking inputs.
* **Recommendation:** Instead of hosting raw public Kaggle tabular files in this repo, consider migrating them to an external reference format or setting strict `.gitignore` rules while providing a `.sh` script that fetches them from Kaggle's public datasets.

## 5. Potential Obsolete Caches or Notebook Checkpoints
**Observation:** Ensure standard ignore rules are active.
* **Recommendation:** Ensure there are no `.ipynb_checkpoints/`, `__pycache__/`, or HuggingFace local cache folders trapped in the commit tree. Verify `.gitignore` explicitly drops these.