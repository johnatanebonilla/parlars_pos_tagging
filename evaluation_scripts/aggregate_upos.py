import pandas as pd
import os

results_dir = "evaluation_results/Pedreguer_homes_ATL_clean"
models = ["UDPipe", "spaCy", "Stanza", "roberta-base", "roberta-v2", "Apertium"]

upos_data = {}

for model in models:
    csv_path = f"{results_dir}/report_upos_{model}.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, index_col=0)
        # We want the 'f1-score' column
        if 'f1-score' in df.columns:
            upos_data[model] = df['f1-score']

# Create a combined dataframe
combined_upos = pd.DataFrame(upos_data)

# Sort by tag name, remove 'accuracy', 'macro avg', 'weighted avg'
combined_upos = combined_upos.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')

# Save to CSV for easy reading
combined_upos.to_csv(f"{results_dir}/combined_upos_f1.csv")
print(combined_upos.to_string())
