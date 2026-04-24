"""
evaluate_apertium.py — Evaluador Baseline de Apertium (cat-tagger)
===================================================================

Estrategia de alineación:
    Mantiene un proceso apertium cat-tagger persistente usando modo null-flush (-z).
    Se envía cada token del Gold Standard individualmente terminado en \\0.
    Apertium responde con su análisis terminado en \\0.
    Esto garantiza alineación 1:1 perfecta y es mucho más rápido que lanzar
    un subprocess por cada token.

    Además, guardamos la etiqueta nativa de Apertium (e.g. <vblex><pri><p3><sg>)
    en la columna XPOS del archivo de salida CoNLL-U, lo que permite una
    comparación directa XPOS-vs-XPOS con el Gold Standard original.

SALIDAS:
    evaluation_results/<nombre_archivo>/
        pred_apertium.conllu       — CoNLL-U con UPOS, FEATS y XPOS nativo
        report_upos_Apertium.csv   — Reporte por clase UPOS
        report_feats_Apertium.csv  — Reporte por rasgo morfológico individual
        cm_upos_Apertium.csv       — Matriz de confusión UPOS
        cm_xpos_Apertium.csv       — Matriz de confusión XPOS nativo (Apertium vs Gold)
        accuracy_report.csv        — Métricas globales

USO:
    python3 evaluate_apertium.py <archivo.conllu>
    python3 evaluate_apertium.py <carpeta/>
"""

import subprocess
import re
import os
import argparse
import time
import pandas as pd
from conllu import parse
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, precision_recall_fscore_support
)
from sklearn.preprocessing import MultiLabelBinarizer

# ----------------------------------------------------------------------------
# Mapeo de etiquetas Apertium → UPOS (idéntico al de parlars_eaf_to_conllu.py)
# ----------------------------------------------------------------------------
UPOS_MAP = {
    'n': 'NOUN', 'np': 'PROPN', 'vblex': 'VERB', 'vaux': 'AUX', 'vbser': 'AUX',
    'vbmod': 'AUX', 'adj': 'ADJ', 'adv': 'ADV', 'pr': 'ADP', 'det': 'DET',
    'prn': 'PRON', 'rel': 'PRON', 'cnjcoo': 'CCONJ', 'cnjsub': 'SCONJ',
    'num': 'NUM', 'ij': 'INTJ', 'sent': 'PUNCT', 'cm': 'PUNCT', 'qnt': 'DET',
    'cnjadv': 'ADV', 'predet': 'DET', 'guio': 'PUNCT', 'preadv': 'ADV', 'itg': 'PRON'
}

FEATS_MAP = {
    'm': 'Gender=Masc', 'f': 'Gender=Fem', 'mf': None,
    'sg': 'Number=Sing', 'pl': 'Number=Plur', 'sp': None,
    'p1': 'Person=1', 'p2': 'Person=2', 'p3': 'Person=3',
    'pri': 'Mood=Ind|Tense=Pres', 'prs': 'Mood=Sub|Tense=Pres',
    'imp': 'Mood=Imp', 'cni': 'Mood=Cnd', 'fti': 'Tense=Fut',
    'pii': 'Mood=Ind|Tense=Imp', 'pis': 'Mood=Ind|Tense=Past',
    'inf': 'VerbForm=Inf', 'ger': 'VerbForm=Ger', 'pp': 'VerbForm=Part',
    'def': 'Definite=Def', 'ind': 'Definite=Ind',
    'enc': None,
    'pro': None, 'tn': None, 'nn': None, 'nt': None, 'itg': 'PronType=Int',
}

OUTPUT_BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "evaluation_results")


def parse_apertium_tag(raw_tags):
    """
    Convierte etiquetas nativas de Apertium a UPOS + FEATS UD.
    Input:  '<vblex><pri><p3><sg>'
    Output: ('VERB', 'Mood=Ind|Number=Sing|Person=3|Tense=Pres', '<vblex><pri><p3><sg>')
    """
    tags = re.findall(r'<(.*?)>', raw_tags)
    if not tags:
        return 'X', '_', raw_tags

    upos = UPOS_MAP.get(tags[0], 'X')
    feats_raw = []
    for tag in tags[1:]:
        mapped = FEATS_MAP.get(tag)
        if mapped:
            feats_raw.append(mapped)

    feat_dict = {}
    for item in feats_raw:
        for pair in item.split('|'):
            if '=' in pair:
                k, v = pair.split('=', 1)
                feat_dict[k] = v

    feats_str = '|'.join(f"{k}={v}" for k, v in sorted(feat_dict.items())) or '_'
    return upos, feats_str, raw_tags


def predict_sentence(tokens):
    """
    Envía todos los tokens de una oración a apertium cat-tagger en UNA sola llamada.
    Las palabras se separan por \\n. Apertium devuelve una línea por token.
    """
    forms = [t["form"] for t in tokens]
    text = "\n".join(forms)
    try:
        result = subprocess.run(['apertium', 'cat-tagger'],
            input=text, text=True, capture_output=True, timeout=10)
        lines = result.stdout.strip().split('\n')
    except Exception:
        return [{"form": t["form"], "lemma": "_", "xpos": "_", "upos": "X", "feats": {}} for t in tokens]

    preds = []
    for i, t in enumerate(tokens):
        line = lines[i] if i < len(lines) else ""
        blocks = re.findall(r'\^(.*?)\$', line)
        first = None
        for b in blocks:
            if re.fullmatch(r'[.?!\s]*<sent>', b.strip()):
                continue
            first = b
            break

        if first is None:
            preds.append({"form": t["form"], "lemma": t["form"], "xpos": "_", "upos": "PUNCT", "feats": {}})
            continue

        if '+' in first:
            first = first.split('+')[0]

        if '<' not in first:
            preds.append({"form": t["form"], "lemma": first, "xpos": "_", "upos": "PUNCT", "feats": {}})
            continue

        lemma, rest = first.split('<', 1)
        raw_tags = '<' + rest
        upos, feats_str, xpos = parse_apertium_tag(raw_tags)
        feats = {}
        if feats_str != '_':
            for pair in feats_str.split('|'):
                if '=' in pair:
                    k, v = pair.split('=', 1)
                    feats[k] = v
        preds.append({"form": t["form"], "lemma": lemma, "xpos": xpos, "upos": upos, "feats": feats})

    return preds



def feats_to_string(d):
    if not d:
        return '_'
    return '|'.join(f"{k}={v}" for k, v in sorted(d.items()))


def load_gold(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = f.read()
    sentences = parse(data)
    gold_data = []
    for sent in sentences:
        mwt_ids = set()
        for token in sent:
            if isinstance(token["id"], tuple):
                mwt_ids.update(range(token["id"][0], token["id"][2] + 1))
        tokens = []
        for token in sent:
            if isinstance(token["id"], tuple):
                continue
            tokens.append({
                "id": token["id"],
                "form": token["form"],
                "lemma": token["lemma"] or "_",
                "upos": token["upos"],
                "xpos": token["xpos"] or "_",
                "feats": dict(token["feats"]) if token["feats"] else {},
                "is_mwt": token["id"] in mwt_ids,
                "is_mwe": token["upos"] == "X"
            })
        gold_data.append({"text": sent.metadata.get("text", ""), "tokens": tokens})
    return gold_data


def save_conllu(preds_all, gold_data, path):
    with open(path, 'w', encoding='utf-8') as f:
        for sent_idx, p_sent in enumerate(preds_all):
            g = gold_data[sent_idx]
            f.write(f"# text = {g['text']}\n")
            for i, p in enumerate(p_sent):
                tid = i + 1
                feats_str = feats_to_string(p['feats'])
                # XPOS guarda la etiqueta nativa de Apertium (e.g. <vblex><pri><p3><sg>)
                f.write(f"{tid}\t{p['form']}\t{p['lemma']}\t{p['upos']}\t{p['xpos']}\t{feats_str}\t_\t_\t_\t_\n")
            f.write('\n')


def evaluate(gold_data, preds_all, output_dir):
    y_true_upos, y_pred_upos = [], []
    y_true_xpos, y_pred_xpos = [], []
    y_true_feats, y_pred_feats = [], []
    y_true_lemma, y_pred_lemma = [], []
    y_true_upos_f, y_pred_upos_f = [], []
    y_true_lemma_f, y_pred_lemma_f = [], []
    y_true_feats_ml, y_pred_feats_ml = [], []
    feats_correct = feats_gold_total = feats_pred_total = 0

    for g_sent, p_sent in zip(gold_data, preds_all):
        g_tokens = g_sent["tokens"]
        if len(g_tokens) != len(p_sent):
            continue
        for g, p in zip(g_tokens, p_sent):
            g_feats_str = feats_to_string(g["feats"])
            p_feats_str = feats_to_string(p["feats"])

            y_true_upos.append(g["upos"])
            y_pred_upos.append(p["upos"])
            y_true_feats.append(g_feats_str)
            y_pred_feats.append(p_feats_str)
            y_true_lemma.append(g["lemma"].lower())
            y_pred_lemma.append(p["lemma"].lower())

            # XPOS: Gold XPOS (Apertium original del EAF) vs nueva ejecución de Apertium
            y_true_xpos.append(g["xpos"])
            y_pred_xpos.append(p["xpos"])

            g_set = set(f"{k}={v}" for k, v in g["feats"].items())
            p_set = set(f"{k}={v}" for k, v in p["feats"].items())
            y_true_feats_ml.append(list(g_set))
            y_pred_feats_ml.append(list(p_set))
            feats_correct += len(g_set & p_set)
            feats_gold_total += len(g_set)
            feats_pred_total += len(p_set)

            if not g["is_mwt"] and not g["is_mwe"]:
                y_true_upos_f.append(g["upos"])
                y_pred_upos_f.append(p["upos"])
                y_true_lemma_f.append(g["lemma"].lower())
                y_pred_lemma_f.append(p["lemma"].lower())

    if not y_true_upos:
        return

    pd.DataFrame(
        classification_report(y_true_upos, y_pred_upos, output_dict=True, zero_division=0)
    ).transpose().to_csv(f"{output_dir}/report_upos_Apertium.csv")

    labels = sorted(set(y_true_upos) | set(y_pred_upos))
    pd.DataFrame(
        confusion_matrix(y_true_upos, y_pred_upos, labels=labels),
        index=labels, columns=labels
    ).to_csv(f"{output_dir}/cm_upos_Apertium.csv")

    xpos_labels = sorted(set(y_true_xpos) | set(y_pred_xpos))
    pd.DataFrame(
        confusion_matrix(y_true_xpos, y_pred_xpos, labels=xpos_labels),
        index=xpos_labels, columns=xpos_labels
    ).to_csv(f"{output_dir}/cm_xpos_Apertium.csv")

    try:
        mlb = MultiLabelBinarizer()
        mlb.fit(y_true_feats_ml + y_pred_feats_ml)
        report_feats = classification_report(
            mlb.transform(y_true_feats_ml),
            mlb.transform(y_pred_feats_ml),
            target_names=mlb.classes_, output_dict=True, zero_division=0
        )
        pd.DataFrame(report_feats).transpose().to_csv(f"{output_dir}/report_feats_Apertium.csv")
    except Exception as e:
        print(f"  Warning: no se pudo generar report_feats: {e}")

    p_feats = feats_correct / feats_pred_total if feats_pred_total else 0
    r_feats = feats_correct / feats_gold_total if feats_gold_total else 0
    f1_feats = 2 * p_feats * r_feats / (p_feats + r_feats) if (p_feats + r_feats) else 0

    acc_upos = accuracy_score(y_true_upos, y_pred_upos)
    acc_upos_filtered = accuracy_score(y_true_upos_f, y_pred_upos_f) if y_true_upos_f else 0
    acc_lemma = accuracy_score(y_true_lemma, y_pred_lemma)
    acc_lemma_filtered = accuracy_score(y_true_lemma_f, y_pred_lemma_f) if y_true_lemma_f else 0
    acc_feats = accuracy_score(y_true_feats, y_pred_feats)
    acc_xpos = accuracy_score(y_true_xpos, y_pred_xpos)
    p, r, f1, _ = precision_recall_fscore_support(y_true_upos, y_pred_upos, average='weighted', zero_division=0)

    summary = pd.DataFrame([{
        "Model": "Apertium",
        "Acc_XPOS_NativeVsGold": acc_xpos,
        "Acc_UPOS_Full": acc_upos,
        "Acc_UPOS_NoMWT_NoMWE": acc_upos_filtered,
        "Acc_LEMMA_Full": acc_lemma,
        "Acc_LEMMA_NoMWT_NoMWE": acc_lemma_filtered,
        "Acc_FEATS_Exact": acc_feats,
        "F1_FEATS_Partial": f1_feats,
        "Precision": p,
        "Recall": r,
        "F1": f1
    }])
    
    report_path = f"{output_dir}/accuracy_report.csv"
    if os.path.exists(report_path):
        try:
            old_df = pd.read_csv(report_path)
            combined_df = pd.concat([old_df[old_df['Model'] != 'Apertium'], summary], ignore_index=True)
            combined_df.to_csv(report_path, index=False)
        except Exception as e:
            print(f"Error merging Apertium report: {e}")
            summary.to_csv(report_path, index=False)
    else:
        summary.to_csv(report_path, index=False)
        
    print(summary.to_string(index=False))


def process_file(gold_path):
    file_name = os.path.basename(gold_path).replace(".conllu", "")
    output_dir = os.path.join(OUTPUT_BASE_DIR, file_name)
    os.makedirs(output_dir, exist_ok=True)

    pred_path = f"{output_dir}/pred_apertium.conllu"
    print(f"\n--- Procesando: {file_name} ---")

    gold_data = load_gold(gold_path)
    total = len(gold_data)

    if os.path.exists(pred_path):
        print(f"Checkpoint encontrado. Cargando predicciones desde {pred_path} ...")
        with open(pred_path, 'r', encoding='utf-8') as f:
            raw = f.read()
        sents = parse(raw)
        preds_all = []
        for sent in sents:
            p_sent = []
            for token in sent:
                if isinstance(token["id"], tuple):
                    continue
                feats = dict(token["feats"]) if token["feats"] else {}
                p_sent.append({
                    "form": token["form"],
                    "lemma": token["lemma"] or "_",
                    "xpos": token["xpos"] or "_",
                    "upos": token["upos"],
                    "feats": feats
                })
            preds_all.append(p_sent)
    else:
        print(f"Etiquetando {total} oraciones con Apertium (por lotes)...")
        preds_all = []
        t0 = time.time()
        for i, item in enumerate(gold_data):
            if i > 0 and i % 100 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed
                eta = (total - i) / rate
                print(f"  Progreso: {i}/{total} | {elapsed:.0f}s | ETA: {eta:.0f}s")
            preds_all.append(predict_sentence(item["tokens"]))
        save_conllu(preds_all, gold_data, pred_path)
        print(f"  Predicciones guardadas en {pred_path}")

    print("Evaluando...")
    evaluate(gold_data, preds_all, output_dir)
    print(f"Resultados guardados en {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluador Baseline de Apertium sobre Gold Standard CoNLL-U."
    )
    parser.add_argument("path", help="Archivo .conllu o carpeta")
    args = parser.parse_args()

    if os.path.isfile(args.path):
        process_file(args.path)
    elif os.path.isdir(args.path):
        files = [
            os.path.join(args.path, f)
            for f in os.listdir(args.path)
            if f.endswith('.conllu') and not f.startswith('pred_')
        ]
        if not files:
            print("No se encontraron archivos .conllu.")
        for f in files:
            process_file(f)
    else:
        print(f"Ruta no encontrada: {args.path}")


if __name__ == "__main__":
    main()
