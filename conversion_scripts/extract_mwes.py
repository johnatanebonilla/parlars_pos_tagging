import xml.etree.ElementTree as ET
from collections import defaultdict
import re
import csv
import sys
import os

# Usamos la misma función de parseo para obtener las etiquetas UD
def parse_apertium(tag_str):
    if not tag_str or tag_str == "_": return "X", "_"
    clean_tag = tag_str.replace("\\/", "/").strip()
    tags = re.findall(r'<(.*?)>', clean_tag)
    if not tags: return "X", "_"
    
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
    return upos

def extract_mwes(eaf_path, output_csv):
    tree = ET.parse(eaf_path)
    root = tree.getroot()
    
    child_tiers = defaultdict(dict)
    speaker_tiers = []
    for tier in root.findall('.//TIER'):
        tid = tier.get('TIER_ID')
        pref = tier.get('PARENT_REF')
        if not pref:
            if "Participant" in tid or "Entrevistador" in tid: speaker_tiers.append(tid)
        else:
            for s in ['tokenitzada', 'lemmatitzada', 'linginfo']:
                if f"_{s}" in tid: child_tiers[pref][s] = tid

    mwe_data = []
    seen = set()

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
            
        t_c = get_refs(child_tiers[spk].get('tokenitzada', ''))
        l_c = get_refs(child_tiers[spk].get('lemmatitzada', ''))
        i_c = get_refs(child_tiers[spk].get('linginfo', ''))

        for annot in tier_node.findall('./ANNOTATION/ALIGNABLE_ANNOTATION'):
            aid = annot.get('ANNOTATION_ID')
            tk = t_c[aid]
            lm = l_c[aid]
            lg = i_c[aid]
            
            for idx in range(max(len(tk), len(lm), len(lg))):
                form = tk[idx] if idx < len(tk) else "_"
                lemma = lm[idx] if idx < len(lm) else "_"
                ling = lg[idx] if idx < len(lg) else "_"
                
                cf = re.sub(r'<.*?>|/|\[|\]', '', form).strip()
                if not cf: continue
                
                # Es MWE si tiene un espacio y NO es una de nuestras contracciones controladas
                if ' ' in cf:
                    if cf not in seen:
                        seen.add(cf)
                        
                        # Simular cómo se etiqueta en el script (Primera palabra = etiqueta global, resto = X)
                        words = cf.split(' ')
                        ud_tags = []
                        ling_parts = ling.strip().split(' ')
                        
                        for i, w in enumerate(words):
                            if not w: continue
                            this_ling = ling_parts[i] if i < len(ling_parts) else "_"
                            ud_upos = parse_apertium(this_ling)
                            ud_tags.append(f"{w}({ud_upos})")
                        
                        mwe_data.append({
                            'MWE_Surface': cf,
                            'Lemma_Apertium': lemma,
                            'Tags_Apertium': ling,
                            'UD_Tags_Mapped': " + ".join(ud_tags)
                        })

    # Escribir a CSV
    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['MWE_Surface', 'Lemma_Apertium', 'Tags_Apertium', 'UD_Tags_Mapped']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in mwe_data:
            writer.writerow(row)
            
    print(f"CSV generado en {output_csv} con {len(mwe_data)} Multi-Word Expressions únicas.")

if __name__ == "__main__":
    eaf_path = "/core_dataset/parlars/parlars_exp/Pedreguer homes_ATL.EAF"
    out_csv = "/core_dataset/parlars/parlars_exp/mwe_report.csv"
    extract_mwes(eaf_path, out_csv)
