# Parlars POS Tagging & Morphosyntactic Evaluation

This repository contains the pipeline for converting oral Catalan transcriptions (ELAN/EAF) to Universal Dependencies (CoNLL-U) format and evaluating various NLP models against a Gold Standard.

## Project Structure

The experiment is strictly organized into scripts, data, and results for both phases:

### 0. Source Data
- **`data/`**: 
    - `Pedreguer homes_ATL.EAF`: Original source transcription file in ELAN format.

### 1. Conversion Phase
- **`conversion_scripts/`**: 
    - `parlars_eaf_to_conllu.py`: Main conversion script (ELAN to CoNLL-U). It implements specific logic for Catalan enclitics, proclitics, and Multi-Word Expressions (MWE).
    - `extract_mwes.py`: Utility to analyze and extract all locutions detected in the corpus.
- **`conversion_results/`**: 
    - `conversion_logic.md`: Technical documentation of the mapping rules and structural treatment of MWTs/MWEs.
    - `mwe_report.csv`: Extraction of all unique locutions found in the data.
    - `*.conllu`: Generated Gold Standard files (base and clean versions).

### 2. Evaluation Phase
- **`evaluation_scripts/`**: 
    - `evaluate_models.py`: Evaluator for neural models (spaCy, Stanza, UDPipe, RoBERTa).
    - `evaluate_apertium.py`: Baseline evaluator using Apertium (cat-tagger) with 1:1 token alignment.
    - `aggregate_upos.py`: Utility to consolidate cross-model metrics.
- **`evaluation_results/`**: 
    - `evaluation_report.md`: **Final Experiment Report** containing accuracy benchmarks and linguistic analysis.
    - Subdirectories per corpus containing detailed CSVs (Confusion Matrices, per-tag reports, and prediction files).

## How to Run

### Installation
```bash
pip install -r requirements.txt
```

### Data Conversion
To process the source EAF file:
```bash
python3 conversion_scripts/parlars_eaf_to_conllu.py data/Pedreguer\ homes_ATL.EAF
```

### Model Evaluation
Once converted, evaluate all models on the clean CoNLL-U output:
```bash
# Evaluate neural models (UDPipe, spaCy, Stanza, RoBERTa)
python3 evaluation_scripts/evaluate_models.py conversion_results/Pedreguer_homes_ATL_clean.conllu --model all

# Evaluate Apertium baseline
python3 evaluation_scripts/evaluate_apertium.py conversion_results/Pedreguer_homes_ATL_clean.conllu
```

## Results Summary
The consolidated performance results (Lemmatization, UPOS, and FEATS accuracy) are documented in the [Evaluation Report](evaluation_results/evaluation_report.md).
