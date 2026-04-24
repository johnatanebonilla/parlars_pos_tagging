# Parlars POS Tagging & Morphosyntactic Evaluation

This repository contains the pipeline for converting oral Catalan transcriptions (ELAN/EAF) to Universal Dependencies (CoNLL-U) format and evaluating various NLP models against a Gold Standard.

## Project Structure

The experiment is strictly organized into scripts and results for both phases:

### 1. Conversion
- **`conversion_scripts/`**: 
    - `parlars_eaf_to_conllu.py`: Main conversion script (ELAN to CoNLL-U).
    - `extract_mwes.py`: Utility to analyze Multi-Word Expressions.
    - `extract_elan_tiers.py`: Helper to extract ELAN tiers.
- **`conversion_results/`**: 
    - `conversion_logic.md`: Technical documentation of the mapping and MWT/MWE logic.
    - `mwe_report.csv`: Extraction of all locutions detected in the corpus.
    - `*.conllu`: Generated Gold Standard files (base and clean versions).

### 2. Evaluation
- **`evaluation_scripts/`**: 
    - `evaluate_models.py`: Evaluator for neural models (spaCy, Stanza, UDPipe, RoBERTa).
    - `evaluate_apertium.py`: Baseline evaluator using Apertium.
    - `aggregate_upos.py`: Metrics aggregation utility.
- **`evaluation_results/`**: 
    - `evaluation_report.md`: **Final Experiment Report** with tables and analysis.
    - Subdirectories per corpus containing detailed CSVs (Confusion Matrices, per-tag reports, etc.).

## How to Run

### Installation
```bash
pip install -r requirements.txt
```

### Data Conversion
```bash
python3 conversion_scripts/parlars_eaf_to_conllu.py data/your_file.eaf
```

### Model Evaluation
```bash
# Evaluate neural models
python3 evaluation_scripts/evaluate_models.py conversion_results/your_file_clean.conllu --model all

# Evaluate Apertium baseline
python3 evaluation_scripts/evaluate_apertium.py conversion_results/your_file_clean.conllu
```

## Results Summary
The final evaluation metrics and linguistic observations are documented in [evaluation_results/evaluation_report.md](evaluation_results/evaluation_report.md).
