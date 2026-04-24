# Conversion Pipeline: ELAN to Universal Dependencies (CoNLL-U)
**Architecture Version:** 1.0
**Corpus:** Parlars (Oral Catalan)

This document describes the architecture of the conversion pipeline, composed primarily of the scripts `parlars_eaf_to_conllu.py` and `extract_mwes.py`. This pipeline is designed to transform linguistic annotations extracted from `.EAF` (ELAN) files into the strict *Universal Dependencies* (UD) standard, thereby preparing a highly accurate *Gold Standard* dataset.

---

## 1. Introduction to the CoNLL-U Format

The target format of this pipeline is **CoNLL-U**, the standard data representation framework used by the Universal Dependencies initiative. It structures annotated text using a plain-text, tab-separated format where each syntactic word or token occupies a single line, and sentences are separated by blank lines.

Every token line must contain exactly 10 fields (columns):
1. **ID**: Word index (integer starting at 1 for each new sentence). May be a range for multi-word tokens (e.g., `1-2`).
2. **FORM**: Word form or punctuation symbol.
3. **LEMMA**: Lemma or stem of the word form.
4. **UPOS**: Universal part-of-speech tag.
5. **XPOS**: Language-specific part-of-speech tag.
6. **FEATS**: List of morphological features (e.g., `Gender=Fem|Number=Sing`).
7. **HEAD**: Head of the current word (ID).
8. **DEPREL**: Universal dependency relation to the HEAD.
9. **DEPS**: Enhanced dependency graph.
10. **MISC**: Any other annotation.

**Handling Missing Information:** 
Because the annotations generated from Apertium inside ELAN focus exclusively on morphology and parts-of-speech, our base corpus does not possess manually traced syntactic dependency trees (HEAD, DEPREL, DEPS) nor certain language-specific tags (XPOS). In strict adherence to CoNLL-U specifications, **any unavailable, unmapped, or empty column is filled with an underscore (`_`)**. This practice ensures the file's structural integrity for automated parsing without fabricating non-existent data.

---

## 2. Input to Output: Pipeline Architecture

The core script, `parlars_eaf_to_conllu.py`, parses the XML structure of ELAN files to extract the transcription and its derived morphological tiers.

### 2.1 ELAN Input Example
The `.EAF` file stores data in highly hierarchical, time-aligned XML tiers. For an utterance like *"e... donant-li menjar"*, ELAN separates the raw text from the tokenized, lemmatized, and linguistic info tiers:

```xml
<!-- Base Transcription Tier -->
<ALIGNABLE_ANNOTATION ANNOTATION_ID="a230" TIME_SLOT_REF1="ts45" TIME_SLOT_REF2="ts46">
    <ANNOTATION_VALUE>e... donant-li menjar</ANNOTATION_VALUE>
</ALIGNABLE_ANNOTATION>

...
<!-- Tokenized Tier (tokenitzada) -->
<REF_ANNOTATION ANNOTATION_REF="a230">
    <ANNOTATION_VALUE>donant-li</ANNOTATION_VALUE>
</REF_ANNOTATION>

<!-- Morphological Tier (linginfo) -->
<REF_ANNOTATION ANNOTATION_REF="a230">
    <!-- Notice the two tags separated by a space indicating two morphological units -->
    <ANNOTATION_VALUE>&lt;vblex&gt;&lt;ger&gt; &lt;prn&gt;&lt;enc&gt;&lt;p3&gt;&lt;mf&gt;&lt;sg&gt;</ANNOTATION_VALUE>
</REF_ANNOTATION>
```

### 2.2 CoNLL-U Output Example
The pipeline reads the XML hierarchy, aligns the tags, handles the multi-word complexities, and renders a strict 10-column UD format. Notice how the missing dependency columns are systematically filled with `_`:

```conllu
# sent_id = 230
# speaker = Participant 1
# start_time = 00:13:26.640
# end_time = 00:13:27.946
# text = e... donant-li menjar
1	e	e	INTJ	_	_	_	_	_	_
2	.	.	PUNCT	_	_	_	_	_	_
3	.	.	PUNCT	_	_	_	_	_	_
4	.	.	PUNCT	_	_	_	_	_	_
5-6	donant-li	_	_	_	_	_	_	_	_
5	donant	donar	VERB	_	VerbForm=Ger	_	_	_	_
6	li	li	PRON	_	Number=Sing|Person=3	_	_	_	_
7	menjar	menjar	VERB	_	VerbForm=Inf	_	_	_	_
```

---

## 3. Translation Engine: Apertium to UD Mapping

The pipeline translates complex Apertium tags into universal morphological categories (`UPOS` and `FEATS`).

### 3.1 Universal Part-of-Speech (UPOS) Mapping

| Apertium | UD (UPOS) | Description |
| :--- | :--- | :--- |
| `n` | `NOUN` | Noun |
| `np` | `PROPN` | Proper Noun |
| `vblex` | `VERB` | Lexical Verb |
| `vaux`, `vbser`, `vbmod` | `AUX` | Auxiliary, modal, or copular verb |
| `adj` | `ADJ` | Adjective |
| `adv`, `cnjadv`, `preadv` | `ADV` | Adverb, adverbial conjunction, pre-adverb |
| `pr` | `ADP` | Adposition (Preposition) |
| `det`, `qnt`, `predet` | `DET` | Determiner, quantifier, pre-determiner |
| `prn`, `rel`, `itg` | `PRON` | Pronoun, relative, interrogative |
| `cnjcoo` | `CCONJ` | Coordinating conjunction |
| `cnjsub` | `SCONJ` | Subordinating conjunction |
| `num` | `NUM` | Numeral |
| `ij` | `INTJ` | Interjection |
| `sent`, `cm`, `guio` | `PUNCT` | Punctuation |
| *empty*, `_`, unknown | `X` | Unknown token or truncated word (reparandum) |
| `EDirecte`, `Dubte`, `Lloc` | `META` | Extralinguistic transcription tag |

### 3.2 Morphological Features (FEATS) Mapping

| Apertium Feature | UD Category | UD Feature (FEATS) |
| :--- | :--- | :--- |
| `m`, `f`, `nt` | Gender | `Gender=Masc`, `Gender=Fem`, `Gender=Neut` |
| `sg`, `pl`, `sp` | Number | `Number=Sing`, `Number=Plur`, `Number=Sing,Plur` |
| `p1`, `p2`, `p3` | Person | `Person=1`, `Person=2`, `Person=3` |
| `pri` | Mood/Tense | `Mood=Ind\|Tense=Pres` |
| `pii` | Mood/Tense | `Mood=Ind\|Tense=Imp` |
| `pis` | Mood/Tense | `Mood=Ind\|Tense=Past` |
| `pfi`, `fti`, `ifi`| Mood/Tense | `Mood=Ind\|Tense=Fut` |
| `cni`, `cnd` | Mood/Tense | `Mood=Cnd` |
| `prs` | Mood/Tense | `Mood=Sub\|Tense=Pres` |
| `pisub` | Mood/Tense | `Mood=Sub\|Tense=Imp` |
| `imp` | Mood/Tense | `Mood=Imp` |
| `inf`, `ger`, `pp` | Verb Form | `VerbForm=Inf`, `VerbForm=Ger`, `VerbForm=Part` |
| `def`, `ind` | Definiteness | `Definite=Def\|PronType=Art`, `Definite=Ind\|PronType=Art` |
| `pos` | Possessive | `Poss=Yes\|PronType=Prs` |
| `dem`, `rel`, `itg`, `tot` | Pronouns | `PronType=Dem`, `PronType=Rel`, `PronType=Int`, `PronType=Tot`|
| `ref` | Reflexive | `Reflex=Yes` |
| `ord` | Numeral | `NumType=Ord` |

---

## 4. Structural Treatment: MWTs vs MWEs

The most critical point for complying with UD in oral Catalan is the algorithmic differentiation between Lexical Unions and Locutions.

### 4.1 Multi-Word Tokens (MWT)
These are combinations of words joined morphologically through hyphens, apostrophes, or direct contractions. In UD, MWTs require a range line (`ID1-ID2`) followed by the broken-down syntactic words in their canonical forms.

*   **Enclitics:** Two separate ELAN cells (e.g., `ferrant` and `-lo`) are detected by their contiguous order and punctuation. The algorithm builds the range, and the hyphen is cleaned in the smaller syntactic unit output.
    *   `10-11 ferrant-lo`
    *   `10 ferrant` (VERB)
    *   `11 lo` (PRON)
*   **Proclitics:** Words joined by apostrophes.
    *   `5-6 s'ha`
    *   `5 s'` (PRON)
    *   `6 ha` (AUX)
*   **Contractions:** A single token (`del`) is decomposed into its syntactic components using explicit static dictionaries.
    *   `3-4 del`
    *   `3 de` (ADP)
    *   `4 el` (DET)
*   **Exceptions (Hyphenated Words):** 
    *   If the token has a hyphen but the tag is a numeral (e.g., `vint-i-cinc` tagged as `<num>`), it is forced to remain as a single token (`5 vint-i-cinc NUM`), in accordance with UD guidelines for Catalan numerals.
    *   If it is a reparandum or stutter (e.g., `sa-`), and there is no contiguous word, it assumes the original form without inventing fictitious ranges and inherits `X` (Unknown).

### 4.2 Multi-Word Expressions (MWE)
These are combinations of words separated by spaces that conceptually (and according to the Apertium tagger) act as a single syntactic unit or locution.

In UD, spaces force each word to be treated independently and connected syntactically (typically via the `fixed` relation). Since Apertium provides **a single global tag** for the entire block (e.g., `<adv>` for `per lo menos`), our pipeline models the expression as follows:
*   The **first token** inherits the global structural tag (UPOS and FEATS).
*   The **subsequent tokens** assume the `X` (unknown) identity and empty features `_`.

**MWE Examples in CoNLL-U:**

*   **Adverbial Locutions:**
    ```conllu
    # per lo menos -> Apertium: <adv>
    1   per     per     ADV     _
    2   lo      lo      X       _
    3   menos   menos   X       _
    ```

    ```conllu
    # a poc a poc -> Apertium: <adv>
    1   a       a       ADV     _
    2   poc     poc     X       _
    3   a       a       X       _
    4   poc     poc     X       _
    ```

*   **Verbal Locutions:**
    ```conllu
    # hi ha -> Apertium: <vblex>
    1   hi      haver-hi   VERB    _
    2   ha      haver-hi   X       _
    ```

*   **Complex Quantifiers:**
    ```conllu
    # una pila de -> Apertium: <qnt>
    1   una     una     DET     _
    2   pila    pila    X       _
    3   de      de      X       _
    ```

### 4.3 Analytical Diagnosis: `extract_mwes.py`
To maintain an empirical record of Multi-Word Expressions, the pipeline is accompanied by the `extract_mwes.py` script. This script transversely analyzes the base XML and extracts all locutions that Apertium originally grouped together.

The result is an analytical document (`mwe_report.csv`) containing over 150 unique instances extracted from the corpus. This report is the primary tool for auditing the behavior of downstream syntactic analyzers when processing or recomposing sequences that humans identify as atomic locutions.

---

## 5. Generated Output Types

For each processed transcription, `parlars_eaf_to_conllu.py` generates two different representations to ensure both traceability and utility:

1.  **Base File (`[filename].conllu`)**
    *   **Purpose:** Debugging, direct linguistic inspection, and preservation of raw data.
    *   **Features:** Maintains the extralinguistic tokens generated by human transcribers (e.g., annotations of places `<Lloc>` or doubts `<Dubte>`). These are printed with the UPOS set to `META`.
2.  **Clean File (`[filename]_clean.conllu`)**
    *   **Purpose:** NLP Model Training and Evaluation (The actual *Gold Standard*).
    *   **Features:** All `META` transcription annotations are discarded during printing. The script dynamically readjusts all subsequent token IDs to prevent structural gaps and maintain strict UD compliance. The `# text` field is fully sanitized, simulating raw natural language input.
