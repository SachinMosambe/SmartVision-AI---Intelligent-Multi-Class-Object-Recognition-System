import pandas as pd
import json

# Load your CSV
df = pd.read_csv("model_comparison_metrics.csv")

# Create JSON files for each row
for _, row in df.iterrows():
    model_name = row["Model"].lower().replace(" ", "").replace("net", "net")  # normalize

    data = {
        "model": row["Model"],
        "accuracy": row["Accuracy (%)"],
        "precision": row["Precision (%)"],
        "recall": row["Recall (%)"],
        "f1_score": row["F1 (%)"],
        "inference_time_ms": row["Inference Time (ms/batch)"],
        "model_size_mb": row["Model Size (MB)"]
    }

    filename = f"{model_name}_results.json"
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)

    print(f"Saved: {filename}")
