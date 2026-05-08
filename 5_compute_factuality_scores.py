import os
from collections import defaultdict

import numpy as np

from utils import load_json, save_json

INPUT_FILE = os.getenv("VERIFICATION_FILE", "outputs/verification_results.json")
OUT_FILE = os.getenv("SCORES_FILE", "outputs/factuality_scores.json")
SUMMARY_FILE = os.getenv("SUMMARY_FILE", "outputs/factuality_summary.json")

LABEL_SCORES = {
    "SUPPORTED": 1.0,
    "CONTRADICTED": 0.0,
    "NOT ENOUGH INFO": 0.5,
}


def score_row(row):
    scores = []
    label_counts = defaultdict(int)
    for verdict in row.get("verification_results", []):
        label = str(verdict.get("label", "NOT ENOUGH INFO")).upper()
        label_counts[label] += 1
        scores.append(LABEL_SCORES.get(label, 0.5))
    return float(np.mean(scores)) if scores else 0.0, dict(label_counts)


def main():
    data = load_json(INPUT_FILE)
    final = []

    for row in data:
        factuality, label_counts = score_row(row)
        final.append(
            {
                "prompt_id": row.get("prompt_id"),
                "domain": row.get("domain"),
                "difficulty": row.get("difficulty"),
                "method": row.get("method"),
                "k": row.get("k"),
                "num_facts": len(row.get("verification_results", [])),
                "label_counts": label_counts,
                "factuality_score": factuality,
            }
        )

    summary_map = defaultdict(list)
    for row in final:
        key = row["method"] if row.get("k") is None else f"{row['method']}_k={row['k']}"
        summary_map[key].append(row["factuality_score"])

    summary = [
        {
            "method": method,
            "mean_factuality_score": float(np.mean(scores)) if scores else 0.0,
            "num_generations": len(scores),
        }
        for method, scores in sorted(summary_map.items())
    ]

    save_json(OUT_FILE, final)
    save_json(SUMMARY_FILE, summary)
    print(f"Saved to {OUT_FILE}")
    print(f"Saved to {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
