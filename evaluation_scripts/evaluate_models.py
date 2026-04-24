import requests
import json
import pandas as pd
import numpy as np
import spacy
from spacy.tokens import Doc
import stanza
from conllu import parse
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.preprocessing import MultiLabelBinarizer
import os
import re
import time
import torch
import functools
import argparse

# --- FIX STANZA LOAD ERROR ---
# PyTorch 2.6 defaults weights_only=True which breaks Stanza's loading of older numpy models.
torch.load = functools.partial(torch.load, weights_only=False)

# --- CONFIGURACIÓN DE MODELOS ---
UDPIPE_API_URL = "https://lindat.mff.cuni.cz/services/udpipe/api/process"
UDPIPE_MODEL = "catalan-ancora-ud-2.12-230717"
SPACY_MODEL = "ca_core_news_trf"
STANZA_LANG = "ca"
HF_MODELS = {
    "roberta-base": "projecte-aina/roberta-base-ca-cased-pos",
    "roberta-v2": "projecte-aina/roberta-base-ca-v2-cased-pos"
}
OUTPUT_BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "evaluation_results")

def load_gold_data(path):
    """Carga un archivo CoNLL-U y extrae el texto y los tokens para evaluación."""
    with open(path, 'r', encoding='utf-8') as f:
        data = f.read()
    sentences = parse(data)
    gold_data = []
    for sent in sentences:
        text = sent.metadata.get("text", "")
        
        # Identificar tokens que son parte de un MWT (Multi-Word Token)
        mwt_ids = set()
        for token in sent:
            if isinstance(token["id"], tuple):
                mwt_ids.update(list(range(token["id"][0], token["id"][2]+1)))
                
        tokens = []
        for token in sent:
            if isinstance(token["id"], tuple): continue # Skip range lines
            
            is_mwt = token["id"] in mwt_ids
            is_mwe = token["upos"] == "X" # Usamos X para las continuaciones de MWE de Apertium
            
            tokens.append({
                "id": token["id"],
                "form": token["form"],
                "lemma": token["lemma"] if token["lemma"] else "_",
                "upos": token["upos"],
                "feats": dict(token["feats"]) if token["feats"] else {},
                "is_mwt": is_mwt,
                "is_mwe": is_mwe
            })
        gold_data.append({"text": text, "tokens": tokens})
    return gold_data

def save_preds_to_conllu(preds_all, gold_data, output_path):
    """Guarda las predicciones de un modelo en un archivo CoNLL-U para comparación directa."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for sent_idx, p_sent in enumerate(preds_all):
            gold_sent = gold_data[sent_idx]
            f.write(f"# text = {gold_sent['text']}\n")
            for i, p_token in enumerate(p_sent):
                token_id = i + 1
                form = p_token['form']
                lemma = p_token.get('lemma', '_')
                upos = p_token['upos']
                feats_str = feats_to_string(p_token['feats']) if p_token['feats'] else "_"
                f.write(f"{token_id}\t{form}\t{lemma}\t{upos}\t_\t{feats_str}\t_\t_\t_\t_\n")
            f.write("\n")

def get_preds_from_conllu(path):
    """Carga predicciones previamente guardadas (Checkpoint)."""
    with open(path, 'r', encoding='utf-8') as f:
        data = f.read()
    sentences = parse(data)
    preds = []
    for sent in sentences:
        sent_preds = []
        for token in sent:
            if isinstance(token["id"], tuple): continue
            sent_preds.append({
                "form": token["form"],
                "lemma": token["lemma"] if token["lemma"] else "_",
                "upos": token["upos"],
                "feats": dict(token["feats"]) if token["feats"] else {}
            })
        preds.append(sent_preds)
    return preds

def get_udpipe_preds_pretokenized(tokens):
    vertical_data = "\n".join([t["form"] for t in tokens])
    params = {
        "model": UDPIPE_MODEL,
        "tokenizer": "none", 
        "tagger": "",
        "parser": "",
        "data": vertical_data
    }
    try:
        response = requests.post(UDPIPE_API_URL, data=params, timeout=15)
        res_json = response.json()
        conllu_output = res_json.get("result", "")
        parsed = parse(conllu_output)
        preds = []
        for sent in parsed:
            for token in sent:
                if isinstance(token["id"], tuple): continue
                preds.append({
                    "form": token["form"],
                    "lemma": token["lemma"] if token["lemma"] else "_",
                    "upos": token["upos"],
                    "feats": dict(token["feats"]) if token["feats"] else {}
                })
        return preds
    except Exception:
        return []

def get_spacy_preds_pretokenized(tokens, nlp):
    words = [t["form"] for t in tokens]
    doc = Doc(nlp.vocab, words=words)
    for name, proc in nlp.pipeline:
        if name != "tokenizer": doc = proc(doc)
    preds = []
    for token in doc:
        feats = {}
        if token.morph:
            for feat in str(token.morph).split("|"):
                if "=" in feat:
                    k, v = feat.split("=")
                    feats[k] = v
        preds.append({"form": token.text, "lemma": token.lemma_ if token.lemma_ else "_", "upos": token.pos_, "feats": feats})
    return preds

def get_stanza_preds_pretokenized(tokens, nlp):
    words = [[t["form"] for t in tokens]]
    doc = nlp(words)
    preds = []
    for sent in doc.sentences:
        for word in sent.words:
            feats = {}
            if word.feats:
                for f in word.feats.split("|"):
                    if "=" in f:
                        k, v = f.split("=")
                        feats[k] = v
            preds.append({"form": word.text, "lemma": word.lemma if word.lemma else "_", "upos": word.upos, "feats": feats})
    return preds

def get_hf_preds_pretokenized(tokens, pipe):
    # Reconstruimos el texto con espacios para predecir con el pipeline
    text = ""
    word_spans = []
    for t in tokens:
        w = t["form"]
        start = len(text)
        text += w
        end = len(text)
        word_spans.append((start, end))
        text += " "
        
    res = pipe(text)
    preds = []
    for start, end in word_spans:
        # Alineación por solapamiento de offsets
        tag = "X"
        for r in res:
            # Si el token predicho cae dentro de nuestra palabra, asignamos su etiqueta
            if (r['start'] >= start and r['end'] <= end) or (r['start'] <= start < r['end']):
                tag = r['entity'] if 'entity' in r else r.get('entity_group', 'X')
                break
        
        # HuggingFace a veces devuelve etiquetas combinadas o con prefijos I-/B-. Limpiamos a UPOS básico.
        clean_tag = tag.split('-')[-1] if '-' in tag else tag
        preds.append({"form": text[start:end], "lemma": "_", "upos": clean_tag, "feats": {}})
    return preds


def feats_to_string(feats_dict):
    if not feats_dict: return "_"
    items = [f"{k}={v}" for k, v in feats_dict.items()]
    return "|".join(sorted(items))

def evaluate_model(gold_all, pred_all, model_name, output_dir):
    y_true_upos, y_pred_upos = [], []
    y_true_feats, y_pred_feats = [], []
    y_true_lemma, y_pred_lemma = [], []
    
    # Listas para métricas filtradas (ignorando MWE y MWT)
    y_true_upos_filtered, y_pred_upos_filtered = [], []
    y_true_lemma_filtered, y_pred_lemma_filtered = [], []
    
    # Variables for FEATS Partial (Micro F1)
    feats_correct = 0
    feats_gold_total = 0
    feats_pred_total = 0
    
    for g_sent, p_sent in zip(gold_all, pred_all):
        if len(g_sent) != len(p_sent) or len(p_sent) == 0:
            continue
        for g, p in zip(g_sent, p_sent):
            g_feats_dict = g["feats"]
            p_feats_dict = p["feats"]
            
            g_feats_str = feats_to_string(g_feats_dict)
            p_feats_str = feats_to_string(p_feats_dict)
            
            y_true_upos.append(g["upos"])
            y_pred_upos.append(p["upos"])
            y_true_feats.append(g_feats_str)
            y_pred_feats.append(p_feats_str)
            
            # Use lowercase for lemma evaluation to be robust
            y_true_lemma.append(g["lemma"].lower())
            y_pred_lemma.append(p.get("lemma", "_").lower())
            
            # Partial FEATS F1 calculation
            g_set = set([f"{k}={v}" for k, v in g_feats_dict.items()]) if g_feats_dict else set()
            p_set = set([f"{k}={v}" for k, v in p_feats_dict.items()]) if p_feats_dict else set()
            
            feats_correct += len(g_set.intersection(p_set))
            feats_gold_total += len(g_set)
            feats_pred_total += len(p_set)
            
            # Filtro para ignorar MWTs y restos de MWEs (marcados como X)
            if not g["is_mwt"] and not g["is_mwe"]:
                y_true_upos_filtered.append(g["upos"])
                y_pred_upos_filtered.append(p["upos"])
                y_true_lemma_filtered.append(g["lemma"].lower())
                y_pred_lemma_filtered.append(p.get("lemma", "_").lower())
            
    if not y_true_upos: return None

    # Métricas Completas
    acc_upos = accuracy_score(y_true_upos, y_pred_upos)
    acc_feats = accuracy_score(y_true_feats, y_pred_feats)
    acc_lemma = accuracy_score(y_true_lemma, y_pred_lemma)
    
    # Partial FEATS F1 (Micro F1 on feature-value pairs)
    p_feats = feats_correct / feats_pred_total if feats_pred_total > 0 else 0.0
    r_feats = feats_correct / feats_gold_total if feats_gold_total > 0 else 0.0
    f1_feats_partial = 2 * p_feats * r_feats / (p_feats + r_feats) if (p_feats + r_feats) > 0 else 0.0
    
    # Métrica Filtrada (Robust Accuracy sin MWT/MWE)
    acc_upos_filtered = accuracy_score(y_true_upos_filtered, y_pred_upos_filtered) if y_true_upos_filtered else 0.0
    acc_lemma_filtered = accuracy_score(y_true_lemma_filtered, y_pred_lemma_filtered) if y_true_lemma_filtered else 0.0

    report_upos = classification_report(y_true_upos, y_pred_upos, output_dict=True, zero_division=0)
    pd.DataFrame(report_upos).transpose().to_csv(f"{output_dir}/report_upos_{model_name}.csv")
    
    labels_upos = sorted(list(set(y_true_upos) | set(y_pred_upos)))
    cm_upos = confusion_matrix(y_true_upos, y_pred_upos, labels=labels_upos)
    pd.DataFrame(cm_upos, index=labels_upos, columns=labels_upos).to_csv(f"{output_dir}/cm_upos_{model_name}.csv")
    
    # --- FEATS MultiLabel Report ---
    y_true_feats_list = []
    y_pred_feats_list = []
    for g_sent, p_sent in zip(gold_all, pred_all):
        if len(g_sent) != len(p_sent) or len(p_sent) == 0: continue
        for g, p in zip(g_sent, p_sent):
            g_list = [f"{k}={v}" for k,v in g["feats"].items()] if g["feats"] else []
            p_list = [f"{k}={v}" for k,v in p["feats"].items()] if p["feats"] else []
            y_true_feats_list.append(g_list)
            y_pred_feats_list.append(p_list)
            
    try:
        mlb = MultiLabelBinarizer()
        mlb.fit(y_true_feats_list + y_pred_feats_list)
        y_true_bin = mlb.transform(y_true_feats_list)
        y_pred_bin = mlb.transform(y_pred_feats_list)
        
        report_feats = classification_report(y_true_bin, y_pred_bin, target_names=mlb.classes_, output_dict=True, zero_division=0)
        pd.DataFrame(report_feats).transpose().to_csv(f"{output_dir}/report_feats_{model_name}.csv")
    except Exception as e:
        print(f"No se pudo generar report_feats para {model_name}: {e}")
    
    p, r, f1, _ = precision_recall_fscore_support(y_true_upos, y_pred_upos, average='weighted', zero_division=0)
    
    return {
        "Model": model_name, 
        "Acc_UPOS_Full": acc_upos, 
        "Acc_UPOS_NoMWT_NoMWE": acc_upos_filtered,
        "Acc_LEMMA_Full": acc_lemma,
        "Acc_LEMMA_NoMWT_NoMWE": acc_lemma_filtered,
        "Acc_FEATS_Exact": acc_feats, 
        "F1_FEATS_Partial": f1_feats_partial,
        "Precision": p, 
        "Recall": r, 
        "F1": f1
    }

def process_file(gold_path, selected_model):
    file_name = os.path.basename(gold_path).replace(".conllu", "")
    output_dir = os.path.join(OUTPUT_BASE_DIR, file_name)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n--- Procesando archivo: {file_name} ---")
    gold_data = load_gold_data(gold_path)
    all_gold_tokens = [item["tokens"] for item in gold_data]
    total = len(gold_data)

    final_metrics = []

    # 1. UDPipe
    if selected_model in ['all', 'udpipe']:
        pred_path = f"{output_dir}/pred_udpipe.conllu"
        if os.path.exists(pred_path):
            print(f"Cargando predicciones de UDPipe desde archivo (Checkpoint)...")
            udpipe_preds = get_preds_from_conllu(pred_path)
        else:
            print("Ejecutando UDPipe (API)...")
            udpipe_preds = []
            for i, item in enumerate(gold_data):
                if i % 100 == 0: print(f"  Progreso UDPipe: {i}/{total}")
                udpipe_preds.append(get_udpipe_preds_pretokenized(item["tokens"]))
            save_preds_to_conllu(udpipe_preds, gold_data, pred_path)
            
        m = evaluate_model(all_gold_tokens, udpipe_preds, "UDPipe", output_dir)
        if m: final_metrics.append(m)

    # 2. spaCy
    if selected_model in ['all', 'spacy']:
        pred_path = f"{output_dir}/pred_spacy.conllu"
        if os.path.exists(pred_path):
            print(f"Cargando predicciones de spaCy desde archivo (Checkpoint)...")
            spacy_preds = get_preds_from_conllu(pred_path)
            m = evaluate_model(all_gold_tokens, spacy_preds, "spaCy", output_dir)
            if m: final_metrics.append(m)
        else:
            print("Ejecutando spaCy (trf)...")
            try:
                nlp = spacy.load(SPACY_MODEL)
                spacy_preds = []
                for i, item in enumerate(gold_data):
                    if i % 500 == 0: print(f"  Progreso spaCy: {i}/{total}")
                    spacy_preds.append(get_spacy_preds_pretokenized(item["tokens"], nlp))
                save_preds_to_conllu(spacy_preds, gold_data, pred_path)
                m = evaluate_model(all_gold_tokens, spacy_preds, "spaCy", output_dir)
                if m: final_metrics.append(m)
            except Exception as e:
                print(f"  Error spaCy: {e}")

    # 3. Stanza
    if selected_model in ['all', 'stanza']:
        pred_path = f"{output_dir}/pred_stanza.conllu"
        if os.path.exists(pred_path):
            print(f"Cargando predicciones de Stanza desde archivo (Checkpoint)...")
            stanza_preds = get_preds_from_conllu(pred_path)
            m = evaluate_model(all_gold_tokens, stanza_preds, "Stanza", output_dir)
            if m: final_metrics.append(m)
        else:
            print("Ejecutando Stanza...")
            try:
                nlp = stanza.Pipeline(lang=STANZA_LANG, processors='tokenize,pos,lemma', tokenize_pretokenized=True)
                stanza_preds = []
                for i, item in enumerate(gold_data):
                    if i % 500 == 0: print(f"  Progreso Stanza: {i}/{total}")
                    stanza_preds.append(get_stanza_preds_pretokenized(item["tokens"], nlp))
                save_preds_to_conllu(stanza_preds, gold_data, pred_path)
                m = evaluate_model(all_gold_tokens, stanza_preds, "Stanza", output_dir)
                if m: final_metrics.append(m)
            except Exception as e:
                print(f"  Error Stanza: {e}")

    # 4. HuggingFace Models
    if selected_model in ['all', 'hf']:
        try:
            from transformers import pipeline
            for hf_key, hf_id in HF_MODELS.items():
                pred_path = f"{output_dir}/pred_{hf_key}.conllu"
                if os.path.exists(pred_path):
                    print(f"Cargando predicciones de HuggingFace ({hf_key}) desde archivo (Checkpoint)...")
                    hf_preds = get_preds_from_conllu(pred_path)
                    m = evaluate_model(all_gold_tokens, hf_preds, hf_key, output_dir)
                    if m: final_metrics.append(m)
                else:
                    print(f"Ejecutando HuggingFace ({hf_key})...")
                    pipe = pipeline("token-classification", model=hf_id, aggregation_strategy="simple")
                    hf_preds = []
                    for i, item in enumerate(gold_data):
                        if i % 500 == 0: print(f"  Progreso {hf_key}: {i}/{total}")
                        hf_preds.append(get_hf_preds_pretokenized(item["tokens"], pipe))
                    save_preds_to_conllu(hf_preds, gold_data, pred_path)
                    m = evaluate_model(all_gold_tokens, hf_preds, hf_key, output_dir)
                    if m: final_metrics.append(m)
        except Exception as e:
            print(f"  Error HuggingFace: {e}")


    if final_metrics:
        report_path = f"{output_dir}/accuracy_report.csv"
        new_df = pd.DataFrame(final_metrics)
        if os.path.exists(report_path):
            try:
                old_df = pd.read_csv(report_path)
                # Unimos y priorizamos los resultados nuevos para los mismos modelos
                combined_df = pd.concat([old_df[~old_df['Model'].isin(new_df['Model'])], new_df], ignore_index=True)
                combined_df.to_csv(report_path, index=False)
            except Exception as e:
                print(f"Error merging report: {e}")
                new_df.to_csv(report_path, index=False)
        else:
            new_df.to_csv(report_path, index=False)
        print(f"Resultados guardados/actualizados en {report_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluar modelos NLP contra un Gold Standard CoNLL-U.")
    parser.add_argument("path", help="Ruta al archivo .conllu o carpeta con archivos")
    parser.add_argument("--model", choices=['all', 'udpipe', 'spacy', 'stanza', 'hf'], default='all', 
                        help="Modelo a evaluar (por defecto: all)")
    args = parser.parse_args()

    if os.path.isfile(args.path):
        process_file(args.path, args.model)
    elif os.path.isdir(args.path):
        files = [os.path.join(args.path, f) for f in os.listdir(args.path) if f.endswith('.conllu') and not f.startswith('pred_')]
        if not files:
            print(f"No se encontraron archivos .conllu en {args.path}")
        else:
            print(f"Se encontraron {len(files)} archivos. Iniciando evaluación por lotes...")
            for f in files:
                process_file(f, args.model)
    else:
        print(f"Error: La ruta {args.path} no existe.")

if __name__ == "__main__":
    main()
