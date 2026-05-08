import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

STAGES = [
    "1_generate_outputs.py",
    "2_extract_atomic_facts.py",
    "3_tavily_retrieval.py",
    "4_varify_facts.py",
    "5_compute_factuality_scores.py",
]


def run_stage(stage):
    print(f"\n=== Running {stage} ===", flush=True)
    subprocess.run([sys.executable, str(BASE_DIR / stage)], cwd=BASE_DIR, check=True)


def main():
    load_dotenv(BASE_DIR / ".env")
    for stage in STAGES:
        if stage == "3_tavily_retrieval.py" and not os.getenv("TAVILY_API_KEY"):
            raise RuntimeError("TAVILY_API_KEY is required before running retrieval.")
        run_stage(stage)
    print("\nPipeline complete. Outputs are in Project/Factuality/outputs")


if __name__ == "__main__":
    main()
