"""
SCRIPT DE CONVERSIÓN ELAN (EAF) A CoNLL-U (v4.0 - Integración de diccionario MWE)
==================================================================================

Esta es una versión extendida de `conversion_scripts/parlars_eaf_to_conllu.py`
que corrige un bug de desalineación de etiquetas en locuciones (MWE) que
contienen además una contracción (ver `diagnosis_mwe_bug.md`), e integra
`mwe_report_checked.csv` como diccionario para rellenar la categoría (UPOS) y
el lema de las palabras internas de las locuciones, que antes quedaban
sistemáticamente en `X` / `_`.

QUÉ CAMBIA RESPECTO AL SCRIPT ORIGINAL
---------------------------------------
1. Bug fix (aplica SIEMPRE, con o sin diccionario): en una celda ELAN
   multi-palabra (una locución), solo la primera palabra consume la etiqueta
   Apertium disponible. Antes, si la locución venía seguida de una
   contracción (ej. "a prop del"), el código consumía etiquetas de más y
   terminaba asignando la etiqueta equivocada a la palabra equivocada
   (ej. "prop" recibía DET). Ahora, si no hay diccionario que lo resuelva,
   esas palabras quedan en X de forma transparente (nunca con un dato
   incorrecto).
2. Diccionario MWE: si la locución completa (tal cual aparece en el corpus,
   sin distinguir mayúsculas/minúsculas) está en `mwe_report_checked.csv`,
   se usa la categoría y el lema revisados manualmente para CADA palabra,
   incluidas las contracciones internas (ej. "al costat de" -> a/ADP,
   el/DET, costat/NOUN, de/ADP), en vez de dejarlas en X.
3. Trazabilidad: los tokens cuya etiqueta proviene del diccionario (y no de
   Apertium) llevan `Source=MWEDict` en la columna MISC, para poder
   auditarlos o excluirlos fácilmente en el futuro.
4. Diagnóstico: al terminar, genera `unmatched_mwes_report.csv` (locuciones
   del corpus que no se encontraron en el diccionario) y
   `alignment_failures_report.csv` (locuciones que sí estaban en el
   diccionario pero cuya alineación con el texto del corpus no pudo
   resolverse con confianza), dentro de la carpeta de salida.

USO
---
    python3 parlars_eaf_to_conllu_full.py "<archivo.eaf o carpeta>" [--mwe-dict <csv>] [--out <carpeta>]

Por defecto usa `../mwe_report_checked.csv` como diccionario y escribe los
resultados en `./results/` (dentro de esta misma carpeta conversion_full/).
"""

import xml.etree.ElementTree as ET
import os
import sys
import csv
import argparse
from collections import defaultdict
import re

from mwe_dictionary import load_mwe_dictionary, align_mwe_segments

DECOMPOSITIONS = {
    'del': ('de', 'el'), 'dels': ('de', 'els'),
    'al': ('a', 'el'), 'als': ('a', 'els'),
    'pel': ('per', 'el'), 'pels': ('per', 'els'),
    'ca': ('casa', 'de'), 'can': ('casa', 'de', 'el'),
    'Al': ('A', 'el'), 'Als': ('A', 'els'),
    'Pel': ('Per', 'el'), 'Pels': ('Per', 'els'),
}


def parse_apertium(tag_str):
    if not tag_str or tag_str == "_": return "X", "_"
    clean_tag = tag_str.replace("\\/", "/").strip()
    tags = re.findall(r'<(.*?)>', clean_tag)
    if not tags:
        if clean_tag in ['.', ',', ';', ':', '!', '?', '...', '/', '(', ')', '[', ']', '-']:
            return "PUNCT", "_"
        return "X", "_"

    if any(m in tags[0] for m in ['EDirecte', 'Dubte', 'Incomprensible', 'Lloc', 'Malnom', 'Onomatopeia']):
        return "META", "_"

    upos_map = {
        'n': 'NOUN', 'np': 'PROPN', 'vblex': 'VERB', 'vaux': 'AUX', 'vbser': 'AUX',
        'vbmod': 'AUX', 'adj': 'ADJ', 'adv': 'ADV', 'pr': 'ADP', 'det': 'DET',
        'prn': 'PRON', 'rel': 'PRON', 'cnjcoo': 'CCONJ', 'cnjsub': 'SCONJ',
        'num': 'NUM', 'ij': 'INTJ', 'sent': 'PUNCT', 'cm': 'PUNCT', 'qnt': 'DET',
        'cnjadv': 'ADV', 'predet': 'DET', 'guio': 'PUNCT', 'preadv': 'ADV', 'itg': 'PRON'
    }
    upos = upos_map.get(tags[0], 'X')

    feats_map = {
        'm': 'Gender=Masc', 'f': 'Gender=Fem', 'nt': 'Gender=Neut',
        'sg': 'Number=Sing', 'pl': 'Number=Plur', 'sp': 'Number=Sing,Plur',
        'p1': 'Person=1', 'p2': 'Person=2', 'p3': 'Person=3',
        'pri': ['Mood=Ind', 'Tense=Pres'], 'pii': ['Mood=Ind', 'Tense=Imp'],
        'pis': ['Mood=Ind', 'Tense=Past'], 'pfi': ['Mood=Ind', 'Tense=Fut'],
        'fti': ['Mood=Ind', 'Tense=Fut'], 'ifi': ['Mood=Ind', 'Tense=Fut'],
        'cni': 'Mood=Cnd', 'cnd': 'Mood=Cnd', 'prs': ['Mood=Sub', 'Tense=Pres'],
        'pisub': ['Mood=Sub', 'Tense=Imp'], 'imp': 'Mood=Imp',
        'inf': 'VerbForm=Inf', 'ger': 'VerbForm=Ger', 'pp': 'VerbForm=Part',
        'def': ['Definite=Def', 'PronType=Art'], 'ind': ['Definite=Ind', 'PronType=Art'],
        'pos': ['Poss=Yes', 'PronType=Prs'], 'dem': 'PronType=Dem',
        'rel': 'PronType=Rel', 'itg': 'PronType=Int', 'tot': 'PronType=Tot',
        'ref': 'Reflex=Yes', 'ord': 'NumType=Ord'
    }
    feats_list = []
    for t in tags:
        if t in feats_map:
            val = feats_map[t]
            if isinstance(val, list):
                feats_list.extend(val)
            else:
                feats_list.append(val)

    feats = "|".join(sorted(list(set(feats_list)))) if feats_list else "_"
    return upos, feats


def format_time(ms):
    return f"{ms // 3600000:02}:{(ms // 60000) % 60:02}:{(ms // 1000) % 60:02}.{ms % 1000:03}"


def _split_raw_word(raw_word, ling_for_word):
    """Reproduce la lógica de segmentación de superficie del script original
    (contracciones estáticas, apóstrofo interno, guion interno) para UNA
    palabra de superficie. Devuelve (components, is_mwt)."""
    if raw_word.lower() in DECOMPOSITIONS or raw_word in DECOMPOSITIONS:
        key = raw_word if raw_word in DECOMPOSITIONS else raw_word.lower()
        comps = DECOMPOSITIONS[key]
        components = [comps[0].capitalize() if raw_word[0].isupper() else comps[0], comps[1]]
        return components, True
    if "'" in raw_word and not raw_word.startswith("'") and not raw_word.endswith("'"):
        idx = raw_word.index("'")
        return [raw_word[:idx + 1], raw_word[idx + 1:]], True
    if len(raw_word) > 1 and '-' in raw_word[1:-1]:
        if "<num>" in (ling_for_word or ""):
            return [raw_word], False
        return raw_word.split('-'), True
    return [raw_word], False


def process_cell(cf, lemmas, lings, mwe_dict, stats):
    """
    Construye la lista de flat_tokens para UNA celda ELAN (uno o varios
    ssws separados por espacio). `stats` es un dict acumulador para el
    reporte de diagnóstico (unmatched / alignment_failures / dict_hits).
    """
    ssws = [w for w in cf.split(' ') if w]
    flat = []

    if len(ssws) <= 1:
        # Palabra única: idéntico al script original (ya funciona bien,
        # incluidas las contracciones aisladas como "del" -> de/ADP + el/DET).
        tag_idx, lemma_idx = 0, 0
        for ssw in ssws:
            components, is_mwt = _split_raw_word(ssw, lings[0] if lings else "")
            for i, comp in enumerate(components):
                clean_comp = comp.lstrip('-') if comp.startswith('-') and len(comp) > 1 else comp
                flat.append({
                    'form': clean_comp,
                    'lemma': lemmas[lemma_idx] if lemma_idx < len(lemmas) else comp,
                    'ling': lings[tag_idx] if tag_idx < len(lings) else "_",
                    'mwt_surf': ssw if (is_mwt and i == 0) else None,
                    'num_components': len(components) if (is_mwt and i == 0) else 0,
                    'upos_override': None,
                    'feats_override': None,
                    'misc': '_',
                })
                tag_idx += 1
                lemma_idx += 1
        return flat

    # --- Celda multi-palabra: locución / MWE ---
    key = cf.lower()
    dict_entry = mwe_dict.get(key)
    aligned = None
    if dict_entry is not None:
        aligned = align_mwe_segments(ssws, dict_entry)
        if aligned is None:
            stats['alignment_failures'].append((cf, dict_entry))
        else:
            stats['dict_hits'].append(cf)
    if dict_entry is None:
        stats['unmatched'].append(cf)

    global_ling = lings[0] if lings else "_"
    lemma_idx = 0

    if aligned is not None:
        for group_i, (raw_word, segs) in enumerate(aligned):
            for i, (seg_form, seg_upos, seg_lemma) in enumerate(segs):
                flat.append({
                    'form': seg_form,
                    'lemma': seg_lemma or (lemmas[lemma_idx] if lemma_idx < len(lemmas) else seg_form),
                    'ling': global_ling if (group_i == 0 and i == 0) else "_",
                    'mwt_surf': raw_word if (len(segs) > 1 and i == 0) else None,
                    'num_components': len(segs) if (len(segs) > 1 and i == 0) else 0,
                    'upos_override': seg_upos,
                    'feats_override': "_",
                    'misc': 'Source=MWEDict',
                })
                lemma_idx += 1
        return flat

    # --- Fallback seguro: sin diccionario (o alineación fallida) ---
    # Solo la PRIMERA palabra consume la única etiqueta Apertium disponible
    # para toda la locución; el resto queda transparentemente en X (nunca
    # se le asigna una etiqueta que pertenezca a otra palabra).
    for w_idx, ssw in enumerate(ssws):
        ling_for_first = global_ling if w_idx == 0 else "_"
        components, is_mwt = _split_raw_word(ssw, ling_for_first)
        for i, comp in enumerate(components):
            clean_comp = comp.lstrip('-') if comp.startswith('-') and len(comp) > 1 else comp
            flat.append({
                'form': clean_comp,
                'lemma': lemmas[lemma_idx] if lemma_idx < len(lemmas) else comp,
                'ling': ling_for_first if i == 0 else "_",
                'mwt_surf': ssw if (is_mwt and i == 0) else None,
                'num_components': len(components) if (is_mwt and i == 0) else 0,
                'upos_override': None,
                'feats_override': None,
                'misc': '_',
            })
            lemma_idx += 1
    return flat


def generate_conllu(all_segments, output_path, mwe_dict, stats, clean=False):
    with open(output_path, 'w', encoding='utf-8') as f:
        sent_id = 1
        for seg in all_segments:
            raw_text = seg['text'].strip()
            if not raw_text or raw_text.lower() == 'x': continue

            clean_ref = re.sub(r'<.*?>|/|\[|\]', '', raw_text).replace(' ', '').lower()

            display_text = raw_text
            if clean:
                display_text = re.sub(r'<.*?>|/|\[|\]', '', raw_text).replace('  ', ' ').strip()
                if not display_text: continue

            f.write(f"# sent_id = {sent_id}\n# speaker = {seg['speaker']}\n")
            f.write(f"# start_time = {format_time(seg['start'])}\n")
            f.write(f"# end_time = {format_time(seg['end'])}\n")
            f.write(f"# text = {display_text}\n")

            flat_tokens = []
            for t_f, t_l, t_i in seg['tokens']:
                cf = re.sub(r'<.*?>|/|\[|\]', '', t_f).strip()
                if not cf: continue
                lemmas = re.split(r'[ #]', t_l)
                lings = t_i.strip().split(' ') if t_i.strip() else []
                flat_tokens.extend(process_cell(cf, lemmas, lings, mwe_dict, stats))

            curr_id = 1
            idx = 0
            has_content = False
            token_buffer = []

            while idx < len(flat_tokens):
                t = flat_tokens[idx]

                if t['num_components'] > 1:
                    end_id = curr_id + t['num_components'] - 1
                    token_buffer.append(f"{curr_id}-{end_id}\t{t['mwt_surf']}\t_\t_\t_\t_\t_\t_\t_\t_\n")

                elif idx + 1 < len(flat_tokens) and t['num_components'] <= 1:
                    next_t = flat_tokens[idx + 1]
                    raw_curr = t['form']
                    raw_next = next_t['form']
                    sep = "" if raw_next.startswith('-') else "-"
                    combined = raw_curr + sep + raw_next
                    if combined.lower() in clean_ref:
                        token_buffer.append(f"{curr_id}-{curr_id+1}\t{combined.replace('--', '-')}\t_\t_\t_\t_\t_\t_\t_\t_\n")

                if t.get('upos_override') is not None:
                    upos, feats = t['upos_override'], t.get('feats_override', '_')
                else:
                    upos, feats = parse_apertium(t['ling'])

                if not (clean and upos == "META"):
                    misc = t.get('misc', '_')
                    token_buffer.append(f"{curr_id}\t{t['form']}\t{t['lemma']}\t{upos}\t{t['ling']}\t{feats}\t_\t_\t_\t{misc}\n")
                    has_content = True
                    curr_id += 1
                idx += 1

            if has_content or not clean:
                for line in token_buffer: f.write(line)
                f.write("\n")
                sent_id += 1


def eaf_to_conllu_main(path, mwe_dict, out_dir, stats):
    try:
        tree = ET.parse(path); root = tree.getroot()
    except Exception as e:
        print(f"Error: {e}"); return

    time_order = {ts.get('TIME_SLOT_ID'): int(ts.get('TIME_VALUE') or 0) for ts in root.findall('.//TIME_SLOT')}
    child_tiers = defaultdict(dict); speaker_tiers = []
    for tier in root.findall('.//TIER'):
        tid = tier.get('TIER_ID'); pref = tier.get('PARENT_REF')
        if not pref:
            if any(x in tid for x in ["Participant", "Entrevistador"]): speaker_tiers.append(tid)
        else:
            for s in ['tokenitzada', 'lemmatitzada', 'linginfo']:
                if f"_{s}" in tid: child_tiers[pref][s] = tid

    all_segments = []
    for spk in speaker_tiers:
        tier_node = root.find(f".//TIER[@TIER_ID='{spk}']")
        if tier_node is None: continue
        def get_refs(tid):
            d = defaultdict(list)
            node = root.find(f".//TIER[@TIER_ID='{tid}']")
            if node is not None:
                for r in node.findall('./ANNOTATION/REF_ANNOTATION'):
                    d[r.get('ANNOTATION_REF')].append(r.find('ANNOTATION_VALUE').text or "")
            return d
        t_c, l_c, i_c = get_refs(child_tiers[spk].get('tokenitzada', '')), get_refs(child_tiers[spk].get('lemmatitzada', '')), get_refs(child_tiers[spk].get('linginfo', ''))
        for annot in tier_node.findall('./ANNOTATION/ALIGNABLE_ANNOTATION'):
            aid = annot.get('ANNOTATION_ID')
            tk, lm, lg = t_c[aid], l_c[aid], i_c[aid]
            seg_tk = [(tk[i] if i < len(tk) else "_", lm[i] if i < len(lm) else "_", lg[i] if i < len(lg) else "_") for i in range(max(len(tk), len(lm), len(lg)))]
            all_segments.append({'speaker': spk, 'text': annot.find('ANNOTATION_VALUE').text or "", 'start': time_order.get(annot.get('TIME_SLOT_REF1'), 0), 'end': time_order.get(annot.get('TIME_SLOT_REF2'), 0), 'tokens': seg_tk})

    all_segments.sort(key=lambda x: x['start'])
    base = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0].replace(' ', '_'))
    generate_conllu(all_segments, f"{base}.conllu", mwe_dict, stats, clean=False)
    generate_conllu(all_segments, f"{base}_clean.conllu", mwe_dict, stats, clean=True)
    print(f"Éxito: {base}.conllu")


def write_diagnostics(stats, out_dir):
    unmatched_counts = defaultdict(int)
    for cf in stats['unmatched']:
        unmatched_counts[cf] += 1
    with open(os.path.join(out_dir, 'unmatched_mwes_report.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['MWE_Surface', 'Occurrences'])
        for cf, n in sorted(unmatched_counts.items(), key=lambda x: -x[1]):
            w.writerow([cf, n])

    with open(os.path.join(out_dir, 'alignment_failures_report.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['MWE_Surface', 'Dictionary_Segments'])
        seen = set()
        for cf, entry in stats['alignment_failures']:
            if cf in seen: continue
            seen.add(cf)
            w.writerow([cf, entry])

    dict_hit_counts = defaultdict(int)
    for cf in stats['dict_hits']:
        dict_hit_counts[cf] += 1
    with open(os.path.join(out_dir, 'dict_applied_report.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['MWE_Surface', 'Occurrences'])
        for cf, n in sorted(dict_hit_counts.items(), key=lambda x: -x[1]):
            w.writerow([cf, n])

    print(f"\nDiagnóstico -> {out_dir}/")
    print(f"  MWE resueltas con diccionario: {len(dict_hit_counts)} locuciones distintas ({len(stats['dict_hits'])} ocurrencias)")
    print(f"  MWE sin entrada en el diccionario: {len(unmatched_counts)} locuciones distintas ({len(stats['unmatched'])} ocurrencias)")
    print(f"  MWE con entrada en el diccionario pero alineación fallida: {len(seen)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('path', help='Archivo .eaf o carpeta con archivos .eaf')
    parser.add_argument('--mwe-dict', default=os.path.join(os.path.dirname(__file__), '..', 'mwe_report_checked.csv'))
    parser.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'results'))
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    dict_diag = []
    mwe_dict = load_mwe_dictionary(args.mwe_dict, diagnostics=dict_diag)
    print(f"Diccionario MWE cargado: {len(mwe_dict)} locuciones únicas desde {args.mwe_dict}")
    if dict_diag:
        with open(os.path.join(args.out, 'dict_load_issues.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['row', 'surface', 'issue', 'detail'])
            w.writeheader()
            w.writerows(dict_diag)
        print(f"  ({len(dict_diag)} filas del CSV origen descartadas/duplicadas -> dict_load_issues.csv)")

    stats = {'unmatched': [], 'alignment_failures': [], 'dict_hits': []}

    p = args.path
    if os.path.isfile(p):
        print(f"Iniciando procesamiento individual: {p}")
        eaf_to_conllu_main(p, mwe_dict, args.out, stats)
    elif os.path.isdir(p):
        print(f"Iniciando procesamiento por lotes en: {p}")
        archivos_eaf = [f for f in sorted(os.listdir(p)) if f.lower().endswith('.eaf')]
        if not archivos_eaf:
            print("No se encontraron archivos .eaf en esta carpeta.")
        else:
            for f in archivos_eaf:
                print(f"\nProcesando -> {f}")
                eaf_to_conllu_main(os.path.join(p, f), mwe_dict, args.out, stats)
    else:
        print(f"Error: La ruta '{p}' no existe o no es válida.")
        sys.exit(1)

    write_diagnostics(stats, args.out)
