# Evaluation Report: Morphosyntactic Analysis of Oral Catalan

## 1. Evaluation Pipeline: Gold Standard vs. Apertium Baseline

The evaluation aims to benchmark state-of-the-art NLP models against a high-fidelity linguistic baseline for oral Catalan. 

### The "Gold Standard" (Revised Apertium)
The Gold Standard consists of manually revised transcriptions where tokens were initially tagged using **Apertium (cat-tagger)** and then corrected by linguistic experts. This dataset preserves oral phenomena such as disfluencies, repetitions, and non-standard forms.

### The "Baseline" (Automated Apertium)
To establish a performance floor, we executed a fresh, automated run of Apertium on the raw text. 
- **Alignment:** We implemented a 1:1 token alignment strategy by processing tokens individually to prevent re-tokenization issues.
- **XPOS Audit:** We preserved the native Apertium tags (e.g., `<vblex><pri><p3><sg>`) in the `XPOS` column to allow direct comparison between the automated output and the human-revised Gold Standard.

---

## 2. Neural Models and Training Data

The following neural models were evaluated. Their performance on the standard **Universal Dependencies (UD) AnCora** corpus is provided as a reference.

| Model | Provider | Training Corpus | UD Version | Task Scope |
| :--- | :--- | :--- | :---: | :--- |
| **spaCy** | Explosion | UD Catalan AnCora | 2.8 | UPOS, Lemma, Feats |
| **UDPipe** | LINDAT | UD Catalan AnCora | 2.17 | UPOS, Lemma, Feats |
| **Stanza** | Stanford | UD Catalan AnCora | 2.8 | UPOS, Lemma, Feats |
| **roberta-base** | AINA | UD Catalan AnCora | *Unknown* | **UPOS Only** |
| **roberta-v2** | AINA | UD Catalan AnCora | *Unknown* | **UPOS Only** |

*Note: The AINA RoBERTa models are specialized for POS tagging. While they achieve high accuracy on standard benchmarks, their scope is limited compared to the full morphosyntactic pipelines of spaCy, UDPipe, and Stanza.*

---

## 3. Evaluation Metrics: The "Filtered" Accuracy

Oral corpora present unique challenges for tokenization due to multi-word tokens (MWT) and multi-word expressions (MWE). To ensure a fair comparison of tagging quality, we report two main accuracy measures:

1.  **Acc_UPOS_Full:** Standard accuracy calculated over all tokens in the dataset.
2.  **Acc_UPOS_Filtered:** This measure isolates tagging performance by **excluding MWTs and MWEs** from the evaluation. This prevents models from being penalized for tokenization mismatches (e.g., how a model splits "del" vs. the Gold Standard) and focuses strictly on the linguistic categorization of unambiguous tokens.

---

## 4. Global Accuracy Results

Summary of performance across evaluated models on the **Pedreguer_homes_ATL_clean** dataset.

### 4.1. Lemmatization Performance
| Model | Acc_LEMMA_Full | Acc_LEMMA_Filtered* |
| :--- | :---: | :---: |
| **UDPipe** | **0.8710** | **0.8858** |
| **Stanza** | 0.8661 | 0.8835 |
| **Apertium** | 0.8636 | 0.8676 |
| **spaCy** | 0.8536 | 0.8691 |

*Note: AINA RoBERTa models are excluded as they do not provide lemmatization.*

### 4.2. UPOS (Part-of-Speech) Performance
| Model | Acc_UPOS_Full | Acc_UPOS_Filtered* | F1_UPOS |
| :--- | :---: | :---: | :---: |
| **roberta-base** | **0.8224** | **0.8590** | 0.7910 |
| **roberta-v2** | 0.8218 | 0.8589 | 0.7989 |
| **UDPipe** | 0.8150 | 0.8471 | 0.7953 |
| **Apertium** | 0.8036 | 0.8418 | 0.7909 |
| **Stanza** | 0.7929 | 0.8273 | 0.7832 |
| **spaCy** | 0.7828 | 0.8174 | 0.7646 |

*\*Filtered: Accuracy excluding Multi-Word Tokens (MWT) and Expressions (MWE).*

### 4.3. Morphological Features (FEATS) Performance
| Model | Acc_FEATS_Exact | F1_FEATS_Partial |
| :--- | :---: | :---: |
| **Apertium** | **0.7576** | **0.8202** |
| **Stanza** | 0.4700 | 0.6753 |
| **UDPipe** | 0.4359 | 0.6864 |
| **spaCy** | 0.4331 | 0.6746 |

*Note: AINA RoBERTa models are excluded from this table as they do not provide morphological feature tagging.*

---

## 5. Detailed UPOS Performance (F1-Score per Tag)

This table allows identifying the categories where models encounter the most confusion.

| Tag | UDPipe | spaCy | Stanza | RoBERTa-base | RoBERTa-v2 | Apertium |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ADJ** | 0.447 | 0.424 | 0.379 | 0.473 | 0.495 | **0.668** |
| **ADP** | 0.882 | 0.867 | 0.877 | 0.868 | 0.877 | **0.914** |
| **ADV** | 0.749 | 0.698 | 0.711 | 0.780 | 0.761 | **0.875** |
| **AUX** | 0.848 | **0.875** | 0.842 | **0.877** | 0.865 | 0.721 |
| **CCONJ** | 0.953 | 0.940 | **0.959** | 0.945 | 0.933 | 0.957 |
| **DET** | 0.836 | 0.834 | 0.836 | 0.847 | 0.856 | **0.856** |
| **INTJ** | 0.000 | 0.351 | 0.436 | 0.000 | 0.000 | **0.569** |
| **NOUN** | 0.807 | 0.783 | 0.764 | 0.802 | **0.830** | 0.773 |
| **NUM** | 0.842 | 0.765 | 0.826 | 0.821 | 0.815 | **0.857** |
| **PRON** | 0.757 | 0.757 | 0.793 | 0.789 | 0.800 | **0.825** |
| **PROPN** | 0.698 | 0.393 | 0.357 | 0.659 | 0.604 | **0.807** |
| **PUNCT** | **0.997** | 0.894 | 0.991 | **0.998** | 0.984 | 0.796 |
| **SCONJ** | 0.469 | 0.491 | 0.479 | 0.472 | 0.492 | **0.857** |
| **VERB** | 0.842 | 0.845 | 0.802 | 0.851 | 0.845 | **0.865** |

### Key Observations:
1.  **Apertium Strength:** Shows superior performance in **ADJ, ADV, SCONJ,** and **PROPN**. Its dictionary-based approach is highly effective for these categories in oral Catalan.
2.  **RoBERTa Blind Spots:** While achieving high global accuracy, RoBERTa models fail completely on **INTJ** (interjections), which are highly frequent in oral corpora.
3.  **Lemmatization:** **UDPipe** is the most consistent model for lemmatization (87.1%).
4.  **Adjective Challenge:** All models (especially neural ones) show a significant drop in performance for Adjectives compared to standard written Catalan benchmarks.
