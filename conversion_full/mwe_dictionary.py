"""
DICCIONARIO DE MWE (Multi-Word Expressions) PARA CATALÁN ORAL
================================================================

Este módulo carga `mwe_report_checked.csv` (lista de locuciones catalanas
revisadas manualmente, con la categoría UPOS y el lema de CADA palabra que
compone la locución) y la convierte en un diccionario utilizable por el
conversor `parlars_eaf_to_conllu_full.py`.

POR QUÉ HACE FALTA
-------------------
Apertium (el tagger usado dentro de ELAN) asigna UNA sola etiqueta
morfosintáctica global a las locuciones que reconoce como una unidad léxica
(ej. "hi ha" -> <vblex>, "a prop de" -> <pr>). Eso significa que, a nivel de
la fuente, no existe información de categoría para la 2a, 3a... palabra de
la locución. El pipeline original rellenaba ese hueco con `X` (o, en casos
donde la locución se combina con una contracción como "del", terminaba
asignando por error la etiqueta de una palabra a la palabra vecina; ver
`diagnosis_mwe_bug.md`).

Esta lista (`mwe_report_checked.csv`) es una fuente EXTERNA que ya trae la
categoría correcta para cada palabra de cada locución, por lo que puede
usarse como diccionario de consulta para completar (nunca para inventar)
esa información ausente.

FORMATO DE ORIGEN (mwe_report_checked.csv)
-------------------------------------------
CSV separado por `;`, columnas: MWE_Surface;Lemma_Apertium;Tags_Apertium;UD_Tags_Mapped
La columna UD_Tags_Mapped tiene el formato (con inconsistencias menores de
puntuación que este parser tolera):
    palabra1(UPOS, lema1) + palabra2(UPOS, lema2) + ...
"""

import csv
import re

UPOS_ALIASES = {
    "PROP": "PROPN",
}

VALID_UPOS = {
    "NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "ADP", "DET", "PRON",
    "CCONJ", "SCONJ", "NUM", "INTJ", "PUNCT", "X", "SYM", "META",
}

# Mismas contracciones estáticas que usa parlars_eaf_to_conllu.py, para poder
# predecir cuántos tokens UD produce cada palabra de superficie antes de
# alinearla con el diccionario.
DECOMPOSITIONS = {
    'del': ('de', 'el'), 'dels': ('de', 'els'),
    'al': ('a', 'el'), 'als': ('a', 'els'),
    'pel': ('per', 'el'), 'pels': ('per', 'els'),
    'ca': ('casa', 'de'), 'can': ('casa', 'de', 'el'),
    'Al': ('A', 'el'), 'Als': ('A', 'els'),
    'Pel': ('Per', 'el'), 'Pels': ('Per', 'els'),
}

_SEG_RE = re.compile(r'^\s*(.*?)\s*\(+\s*([A-Za-z]+)\s*(?:,\s*([^)]*?))?\s*\)+\s*$')


def _parse_segment(seg):
    """Parsea un segmento 'palabra(UPOS, lema)' -> (form, upos, lemma) o None."""
    m = _SEG_RE.match(seg)
    if not m:
        return None
    form, upos, lemma = m.groups()
    upos = UPOS_ALIASES.get(upos.upper(), upos.upper())
    lemma = (lemma or "").strip() or form
    return form.strip(), upos, lemma


def _words_needed(raw_word):
    """Cuántos tokens UD se espera que produzca esta palabra de superficie,
    según las mismas reglas de MWT que usa el conversor principal."""
    if raw_word.lower() in DECOMPOSITIONS or raw_word in DECOMPOSITIONS:
        return 2
    if "'" in raw_word and not raw_word.startswith("'") and not raw_word.endswith("'"):
        return 2
    if len(raw_word) > 1 and '-' in raw_word[1:-1]:
        return len(raw_word.split('-'))
    return 1


def align_mwe_segments(raw_words, segments):
    """
    Alinea las palabras de superficie (tal y como aparecen en el corpus,
    p.ej. ['al', 'costat']) con los segmentos del diccionario (p.ej.
    [('a','ADP','a'), ('el','DET','el'), ('costat','NOUN','costat')]).

    Devuelve una lista de grupos [(raw_word, [seg, seg, ...]), ...] o None
    si la alineación no puede resolverse con confianza (nunca adivina).
    """
    groups = []
    di = 0
    for w in raw_words:
        need = _words_needed(w)
        if di + need > len(segments):
            return None
        groups.append((w, segments[di:di + need]))
        di += need
    if di != len(segments):
        return None
    return groups


def load_mwe_dictionary(csv_path, diagnostics=None):
    """
    Carga mwe_report_checked.csv en un diccionario:
        { surface_lowercase: [(form, upos, lemma), ...] }

    `diagnostics`, si se pasa una lista, se rellena con filas descartadas
    (mal formadas o duplicadas) para poder auditarlas.
    """
    mwe_dict = {}
    seen_keys = set()

    with open(csv_path, encoding='utf-8-sig') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)
        for row_num, row in enumerate(reader, start=2):
            if len(row) < 4:
                if diagnostics is not None:
                    diagnostics.append({
                        'row': row_num, 'surface': ';'.join(row),
                        'issue': 'columnas_insuficientes', 'detail': str(row),
                    })
                continue
            surface, lemma, tags, ud_tags = row[0], row[1], row[2], row[3]
            key = surface.strip().lower()
            if not key:
                continue

            segs = []
            parse_ok = True
            for seg_str in ud_tags.split(' + '):
                parsed = _parse_segment(seg_str)
                if parsed is None:
                    parse_ok = False
                    break
                segs.append(parsed)

            if not parse_ok:
                if diagnostics is not None:
                    diagnostics.append({
                        'row': row_num, 'surface': surface,
                        'issue': 'segmento_no_parseable', 'detail': ud_tags,
                    })
                continue

            if key in seen_keys:
                if diagnostics is not None:
                    diagnostics.append({
                        'row': row_num, 'surface': surface,
                        'issue': 'clave_duplicada_se_ignora',
                        'detail': f'ya existe una entrada para "{key}"',
                    })
                continue

            seen_keys.add(key)
            mwe_dict[key] = segs

    return mwe_dict


if __name__ == "__main__":
    import sys
    import os
    path = sys.argv[1] if len(sys.argv) > 1 else "mwe_report_checked.csv"
    diag = []
    d = load_mwe_dictionary(path, diagnostics=diag)
    print(f"Entradas cargadas en el diccionario: {len(d)}")
    print(f"Filas descartadas: {len(diag)}")
    for item in diag:
        print(" -", item)
