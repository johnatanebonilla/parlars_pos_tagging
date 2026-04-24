"""
SCRIPT DE CONVERSIÓN ELAN (EAF) A CoNLL-U (v3.0 - Arquitectura de Tokenización Definitiva)
========================================================================================

Este script procesa archivos de transcripción .eaf (ELAN) y los convierte al formato CoNLL-U,
implementando una separación de Multi-Word Tokens (MWT) y Multi-Word Expressions (MWE)
estrictamente basada en los estándares de Universal Dependencies.

INSTRUCCIONES DE USO:
--------------------
Puedes ejecutar este script de dos maneras:

1. Para convertir un solo archivo:
   python3 parlars_eaf_to_conllu.py "/ruta/al/archivo.eaf"

2. Para convertir TODOS los archivos de una carpeta (Batch processing):
   python3 parlars_eaf_to_conllu.py "/ruta/a/la/carpeta/"

El script generará dos archivos de salida por cada EAF procesado:
- [nombre].conllu: Versión que conserva tokens meta (ej. marcas de transcripción).
- [nombre]_clean.conllu: Versión limpia de metas, ideal para entrenar/evaluar modelos.
"""

import xml.etree.ElementTree as ET
import os
import sys
from collections import defaultdict
import re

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

def generate_conllu(all_segments, output_path, clean=False):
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
            
            # 1. Primera pasada: extraer componentes sintácticos
            flat_tokens = []
            for t_f, t_l, t_i in seg['tokens']:
                cf = re.sub(r'<.*?>|/|\[|\]', '', t_f).strip()
                if not cf: continue
                
                # Separar por espacios (MWE)
                ssws = cf.split(' ')
                lemmas = re.split(r'[ #]', t_l)
                lings = t_i.strip().split(' ')
                
                tag_idx = 0
                lemma_idx = 0
                
                for ssw in ssws:
                    if not ssw: continue
                    
                    components = []
                    is_mwt = False
                    mwt_surf = ssw
                    
                    if ssw.lower() in DECOMPOSITIONS:
                        comps = DECOMPOSITIONS[ssw.lower()]
                        components = [comps[0].capitalize() if ssw[0].isupper() else comps[0], comps[1]]
                        is_mwt = True
                    elif len(ssw) > 1 and '-' in ssw[1:-1]:
                        # Excepción: no partir si la etiqueta indica que es un número
                        this_ling = lings[tag_idx] if tag_idx < len(lings) else ""
                        if "<num>" in this_ling:
                            components = [ssw]
                        else:
                            components = ssw.split('-')
                            is_mwt = True
                    else:
                        components = [ssw]
                        
                    for i, comp in enumerate(components):
                        clean_comp = comp.lstrip('-') if comp.startswith('-') and len(comp) > 1 else comp
                        flat_tokens.append({
                            'form': clean_comp,
                            'raw_form': comp,
                            'lemma': lemmas[lemma_idx] if lemma_idx < len(lemmas) else comp,
                            'ling': lings[tag_idx] if tag_idx < len(lings) else "_",
                            'mwt_surf': mwt_surf if (is_mwt and i == 0) else None,
                            'num_components': len(components) if (is_mwt and i == 0) else 0,
                            'raw_group_form': ssw # Para saber quién era su "grupo" original en el ELAN
                        })
                        tag_idx += 1
                        lemma_idx += 1

            # 2. Segunda pasada: Imprimir generando rangos donde proceda
            curr_id = 1
            idx = 0
            has_content = False
            token_buffer = []
            
            while idx < len(flat_tokens):
                t = flat_tokens[idx]
                
                # Rango interno ya detectado (ej. del -> de, el | donant-li -> donant, li)
                if t['num_components'] > 1:
                    end_id = curr_id + t['num_components'] - 1
                    token_buffer.append(f"{curr_id}-{end_id}\t{t['mwt_surf']}\t_\t_\t_\t_\t_\t_\t_\t_\n")
                    
                # Rango por unión con el SIGUIENTE token ELAN (ej. ferrant + -lo | Explica + li)
                elif idx + 1 < len(flat_tokens) and t['num_components'] <= 1:
                    next_t = flat_tokens[idx+1]
                    
                    # Intentamos unirlos si pertenecen a diferentes "grupos" originales de ELAN
                    if t.get('raw_group_form') != next_t.get('raw_group_form') or True:
                        raw_curr = t.get('raw_form', t['form'])
                        raw_next = next_t.get('raw_form', next_t['form'])
                        sep = "" if raw_next.startswith('-') else "-"
                        combined = raw_curr + sep + raw_next
                        
                        # Comparamos con el texto limpio sin espacios
                        if combined.lower() in clean_ref:
                            token_buffer.append(f"{curr_id}-{curr_id+1}\t{combined.replace('--', '-')}\t_\t_\t_\t_\t_\t_\t_\t_\n")

                # Imprimir el token actual
                upos, feats = parse_apertium(t['ling'])
                if not (clean and upos == "META"):
                    token_buffer.append(f"{curr_id}\t{t['form']}\t{t['lemma']}\t{upos}\t{t['ling']}\t{feats}\t_\t_\t_\t_\n")
                    has_content = True
                    curr_id += 1
                idx += 1
                
            if has_content or not clean:
                for line in token_buffer: f.write(line)
                f.write("\n")
                sent_id += 1

def eaf_to_conllu_main(path):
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
            seg_tk = [(tk[i] if i<len(tk) else "_", lm[i] if i<len(lm) else "_", lg[i] if i<len(lg) else "_") for i in range(max(len(tk), len(lm), len(lg)))]
            all_segments.append({'speaker': spk, 'text': annot.find('ANNOTATION_VALUE').text or "", 'start': time_order.get(annot.get('TIME_SLOT_REF1'), 0), 'end': time_order.get(annot.get('TIME_SLOT_REF2'), 0), 'tokens': seg_tk})

    all_segments.sort(key=lambda x: x['start'])
    base = os.path.splitext(path)[0].replace(' ', '_')
    generate_conllu(all_segments, f"{base}.conllu")
    generate_conllu(all_segments, f"{base}_clean.conllu", clean=True)
    print(f"Éxito: {base}.conllu")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 parlars_eaf_to_conllu.py <archivo.eaf_o_carpeta>")
        sys.exit(1)
        
    p = sys.argv[1]
    
    # Opción A: Procesar un archivo individual
    if os.path.isfile(p):
        print(f"Iniciando procesamiento individual: {p}")
        eaf_to_conllu_main(p)
        
    # Opción B: Procesar por lotes (batch processing) toda una carpeta
    elif os.path.isdir(p):
        print(f"Iniciando procesamiento por lotes en: {p}")
        archivos_eaf = [f for f in sorted(os.listdir(p)) if f.lower().endswith('.eaf')]
        
        if not archivos_eaf:
            print("No se encontraron archivos .eaf en esta carpeta.")
        else:
            for f in archivos_eaf:
                print(f"\nProcesando -> {f}")
                eaf_to_conllu_main(os.path.join(p, f))
    else:
        print(f"Error: La ruta '{p}' no existe o no es válida.")
