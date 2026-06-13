import os
import pandas as pd
from sklearn.metrics import accuracy_score

# project root = the folder that contains src/ — so paths work from any cwd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# read the benchmark
df = pd.read_excel(os.path.join(ROOT, "data", "benchmark.xlsx"), sheet_name="Items")

# Yes/No -> 1/0
mapping = {"Yes": 1, "No": 0}
df["true"] = df["Expected"].map(mapping)

# the 12 model columns
models = ["GPT-5 mini", "gpt-oss-120b", "Claude Opus 4.8", "Claude Haiku 4.5",
          "Llama 4 Scout", "Mistral Small 4", "Gemini 3.5 Flash", "Aya Expanse 32B",
          "Deepseek-R1", "gpt-oss-20b", "Gemma 4-31b", "Llama 3.3 70B"]


# accuracy for each model inside each group of a column, saved to one csv
def accuracy_by(column, out_file):
    rows = []
    for group in df[column].unique():
        part = df[df[column] == group]
        for model in models:
            acc = accuracy_score(part["true"], part[model].map(mapping))
            rows.append({column: group, "model": model, "accuracy": round(acc, 3)})
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, out_file), index=False)
    print("saved", out_file)


accuracy_by("Language", "results/language_metrics.csv")        # English vs Turkish
accuracy_by("Inference_Type", "results/condition_metrics.csv")  # implicature vs entailment
accuracy_by("Scale_Class", "results/scale_metrics.csv")         # closed vs open
