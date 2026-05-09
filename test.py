import json
import os
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

EVIDENCE_FILE = OUTPUT_DIR / "test_retrieved_evidence.json"
VERIFICATION_FILE = OUTPUT_DIR / "test_verification_results.json"
SCORES_FILE = OUTPUT_DIR / "test_factuality_scores.json"
SUMMARY_FILE = OUTPUT_DIR / "test_factuality_summary.json"


def write_fixture():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fixture = [
        {
            "prompt_id": "test_true",
            "prompt": "Check a known true factual statement.",
            "method": "smoke_test",
            "output": "Paris is the capital of France.",
            "atomic_facts": ["Paris is the capital of France."],
            "evidence": [
                {
                    "fact": "Paris is the capital of France.",
                    "results": [
                        {
                            "content": (
                                "Paris is the capital and most populous city of France. "
                                "It is the country's political, cultural, and economic center."
                            )
                        }
                    ],
                }
            ],
        },
        {
            "prompt_id": "test_false",
            "prompt": "Check a known false factual statement.",
            "method": "smoke_test",
            "output": "The Eiffel Tower is located in Berlin, Germany.",
            "atomic_facts": ["The Eiffel Tower is located in Berlin, Germany."],
            "evidence": [
                {
                    "fact": "The Eiffel Tower is located in Berlin, Germany.",
                    "results": [
                        {
                            "content": (
                                "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
                                "in Paris, France. It is not located in Berlin, Germany."
                            )
                        }
                    ],
                }
            ],
        },
    ]
    EVIDENCE_FILE.write_text(json.dumps(fixture, indent=2), encoding="utf-8")


def run_stage(script, env):
    subprocess.run([sys.executable, str(BASE_DIR / script)], cwd=BASE_DIR, env=env, check=True)


def main():
    write_fixture()

    env = os.environ.copy()
    env.setdefault("BATCH_SIZE", "2")
    env["EVIDENCE_FILE"] = str(EVIDENCE_FILE)
    env["VERIFICATION_FILE"] = str(VERIFICATION_FILE)
    env["SCORES_FILE"] = str(SCORES_FILE)
    env["SUMMARY_FILE"] = str(SUMMARY_FILE)

    run_stage("4_varify_facts.py", env)
    run_stage("5_compute_factuality_scores.py", env)

    results = json.loads(VERIFICATION_FILE.read_text(encoding="utf-8"))
    labels = {
        row["prompt_id"]: row["verification_results"][0]["label"]
        for row in results
        if row.get("verification_results")
    }

    print("\nSmoke test labels:")
    for prompt_id, label in labels.items():
        print(f"{prompt_id}: {label}")

    expected = {
        "test_true": "SUPPORTED",
        "test_false": "CONTRADICTED",
    }
    failures = {
        prompt_id: {"expected": expected_label, "got": labels.get(prompt_id)}
        for prompt_id, expected_label in expected.items()
        if labels.get(prompt_id) != expected_label
    }

    if failures:
        print("\nSmoke test failed:")
        print(json.dumps(failures, indent=2))
        raise SystemExit(1)

    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
