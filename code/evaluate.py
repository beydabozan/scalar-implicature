import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# project root = the folder that contains src/ — so paths work from any cwd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# read the benchmark
df = pd.read_excel(os.path.join(ROOT, "data", "benchmark.xlsx"), sheet_name="Items")

# Yes/No -> 1/0
mapping = {"Yes": 1, "No": 0}
y_true = df["Expected"].map(mapping)

# the 12 model columns
models = ["GPT-5 mini", "gpt-oss-120b", "Claude Opus 4.8", "Claude Haiku 4.5",
          "Llama 4 Scout", "Mistral Small 4", "Gemini 3.5 Flash", "Aya Expanse 32B",
          "Deepseek-R1", "gpt-oss-20b", "Gemma 4-31b", "Llama 3.3 70B"]

rows = []
for model in models:
    y_pred = df[model].map(mapping)
    rows.append({
        "model": model,
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "precision": round(precision_score(y_true, y_pred), 3),
        "recall": round(recall_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),
    })

results = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
print(results.to_string(index=False))

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
results.to_csv(os.path.join(ROOT, "results", "overall_metrics.csv"), index=False)
print("\nsaved results/overall_metrics.csv")
