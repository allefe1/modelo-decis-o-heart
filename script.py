import csv
import json
from collections import defaultdict

print("=== 1. REQUIREMENTS.TXT ===")
with open("requirements.txt", "r", encoding="utf-8") as f:
    print(f.read().strip())

print("\n=== 2. CÉLULAS DO NOTEBOOK (PIPELINE / MODELO / MÉTRICAS / SAVE) ===")
with open("modelo_doenca_cardiaca.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

keywords = ["pkl", "joblib", "dump", "Pipeline", "ColumnTransformer", "classification_report", "roc_auc", "best_"]
for i, cell in enumerate(nb.get("cells", [])):
    src = "".join(cell.get("source", []))
    if any(k in src for k in keywords):
        print(f"\n--- Célula {i} ({cell.get('cell_type')}) ---")
        print(src)

print("\n=== 3. RESUMO DO HEART.CSV ===")
with open("heart.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    cols = defaultdict(list)
    total = 0
    for row in reader:
        total += 1
        for k, v in row.items():
            cols[k].append(v)

print(f"Total de linhas: {total}")
for col, vals in cols.items():
    try:
        nums = [float(x) for x in vals]
        print(f"{col} (numérico): min={min(nums)}, max={max(nums)}, unicos={len(set(nums))}")
    except ValueError:
        print(f"{col} (categórico): {sorted(set(vals))}")