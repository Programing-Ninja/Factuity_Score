import os

import torch
from rich.progress import track
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import (
    configure_torch,
    load_json,
    model_kwargs,
    parse_json_fragment,
    prepare_tokenizer,
    save_json,
    strip_prompt_from_outputs,
)

configure_torch()

MODEL_ID = os.getenv("JUDGE_MODEL_ID", os.getenv("RISKY_MODEL_ID", "meta-llama/Llama-3.1-8B"))
INPUT_FILE = os.getenv("EVIDENCE_FILE", "outputs/retrieved_evidence.json")
OUT_FILE = os.getenv("VERIFICATION_FILE", "outputs/verification_results.json")
BATCH_SIZE = int(os.getenv("VERIFY_BATCH_SIZE", os.getenv("BATCH_SIZE", "2")))
MAX_NEW_TOKENS = int(os.getenv("VERIFY_MAX_NEW_TOKENS", "128"))
MAX_EVIDENCE_CHARS = int(os.getenv("MAX_EVIDENCE_CHARS", "4000"))

VALID_LABELS = {"SUPPORTED", "CONTRADICTED", "NOT ENOUGH INFO"}


def build_prompt(fact, evidence_text):
    return f"""FACT:
{fact}

EVIDENCE:
{evidence_text}

Determine whether the fact is one of:
- SUPPORTED
- CONTRADICTED
- NOT ENOUGH INFO

Return JSON only:
{{
  "label": "...",
  "confidence": 0.0
}}
"""


def normalize_verdict(raw_text):
    parsed = parse_json_fragment(raw_text, {})
    if not isinstance(parsed, dict):
        parsed = {}

    label = str(parsed.get("label", "")).upper().strip()
    if label not in VALID_LABELS:
        upper_text = raw_text.upper()
        if "CONTRADICTED" in upper_text:
            label = "CONTRADICTED"
        elif "SUPPORTED" in upper_text:
            label = "SUPPORTED"
        else:
            label = "NOT ENOUGH INFO"

    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = min(max(confidence, 0.0), 1.0)
    return {"label": label, "confidence": confidence, "raw": raw_text}


def evidence_text(item):
    chunks = []
    for result in item.get("results", []):
        content = result.get("content") or result.get("raw_content") or ""
        if content:
            chunks.append(content.strip())
    return "\n\n".join(chunks)[:MAX_EVIDENCE_CHARS]


def main():
    print(f"Loading verification model: {MODEL_ID}")
    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(MODEL_ID))
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs())
    model.eval()

    data = load_json(INPUT_FILE)
    results = [{**row, "verification_results": []} for row in data]
    verification_rows = []

    for row_idx, row in enumerate(data):
        for item in row.get("evidence", []):
            fact = item.get("fact", "")
            verification_rows.append(
                {
                    "row_idx": row_idx,
                    "fact": fact,
                    "prompt": build_prompt(fact, evidence_text(item)),
                    "num_evidence_results": len(item.get("results", [])),
                }
            )

    for i in track(range(0, len(verification_rows), BATCH_SIZE), description="Verifying facts..."):
        batch = verification_rows[i : i + BATCH_SIZE]
        prompts = [row["prompt"] for row in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        prompt_lengths = [inputs["input_ids"].shape[1]] * len(prompts)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        completions = strip_prompt_from_outputs(outputs, prompt_lengths, tokenizer)

        for item, completion in zip(batch, completions):
            verdict = normalize_verdict(completion)
            results[item["row_idx"]]["verification_results"].append(
                {
                    "fact": item["fact"],
                    "num_evidence_results": item["num_evidence_results"],
                    **verdict,
                }
            )

    save_json(OUT_FILE, results)
    print(f"Saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
