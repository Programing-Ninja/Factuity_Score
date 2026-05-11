import os
import re

import torch
from rich.progress import track
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import (
    configure_torch,
    hf_token_kwargs,
    load_json,
    model_kwargs,
    parse_json_fragment,
    prepare_tokenizer,
    save_json,
    strip_prompt_from_outputs,
)

configure_torch()

MODEL_ID = os.getenv("JUDGE_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")
INPUT_FILE = os.getenv("EVIDENCE_FILE", "outputs/retrieved_evidence.json")
OUT_FILE = os.getenv("VERIFICATION_FILE", "outputs/verification_results.json")
BATCH_SIZE = int(os.getenv("VERIFY_BATCH_SIZE", os.getenv("BATCH_SIZE", "2")))
MAX_NEW_TOKENS = int(os.getenv("VERIFY_MAX_NEW_TOKENS", "128"))
MAX_EVIDENCE_CHARS = int(os.getenv("MAX_EVIDENCE_CHARS", "4000"))
RESCUE_NEI_WITH_OVERLAP = os.getenv("RESCUE_NEI_WITH_OVERLAP", "true").lower() not in {
    "0",
    "false",
    "no",
}
SUPPORT_OVERLAP_THRESHOLD = float(os.getenv("SUPPORT_OVERLAP_THRESHOLD", "0.65"))
USE_LLM_VERIFIER = os.getenv("USE_LLM_VERIFIER", "true").lower() not in {
    "0",
    "false",
    "no",
}

VALID_LABELS = {"SUPPORTED", "CONTRADICTED", "NOT ENOUGH INFO"}
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "which",
    "with",
}


def build_prompt(fact, evidence_text):
    return f"""You are a strict fact verifier.

Use only the EVIDENCE below.

Labels:
- SUPPORTED: the evidence directly supports the fact.
- CONTRADICTED: the evidence directly says the fact is false or gives an incompatible fact.
- NOT ENOUGH INFO: the evidence is missing, unrelated, or too weak.

Return only valid JSON with exactly these keys:
{{
  "label": "SUPPORTED | CONTRADICTED | NOT ENOUGH INFO",
  "confidence": 0.0
}}

FACT:
{fact}

EVIDENCE:
{evidence_text}
"""


def build_model_inputs(tokenizer, verification_rows):
    prompts = [row["prompt"] for row in verification_rows]
    if getattr(tokenizer, "chat_template", None):
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "You are a strict fact verifier. Return only valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
    return prompts


def content_words(text):
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def heuristic_verdict(fact, evidence):
    if not evidence.strip():
        return {
            "label": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "verifier": "heuristic_no_evidence",
        }

    fact_terms = content_words(fact)
    evidence_terms = content_words(evidence)
    if not fact_terms:
        return {
            "label": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "verifier": "heuristic_no_fact_terms",
        }

    overlap = len(fact_terms & evidence_terms) / len(fact_terms)
    if overlap >= SUPPORT_OVERLAP_THRESHOLD:
        return {
            "label": "SUPPORTED",
            "confidence": min(0.85, overlap),
            "verifier": "heuristic_overlap",
            "evidence_overlap": overlap,
        }

    return {
        "label": "NOT ENOUGH INFO",
        "confidence": min(0.5, overlap),
        "verifier": "heuristic_low_overlap",
        "evidence_overlap": overlap,
    }


def normalize_verdict(raw_text, fact, evidence):
    heuristic = heuristic_verdict(fact, evidence)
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
            return {**heuristic, "raw": raw_text}

    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = min(max(confidence, 0.0), 1.0)

    if (
        RESCUE_NEI_WITH_OVERLAP
        and label == "NOT ENOUGH INFO"
        and confidence <= 0.25
        and heuristic["label"] == "SUPPORTED"
    ):
        return {
            **heuristic,
            "verifier": "llm_nei_rescued_by_overlap",
            "raw": raw_text,
        }

    return {
        "label": label,
        "confidence": confidence,
        "verifier": "llm",
        "evidence_overlap": heuristic.get("evidence_overlap"),
        "raw": raw_text,
    }


def evidence_text(item):
    chunks = []
    for idx, result in enumerate(item.get("results", []), start=1):
        title = result.get("title") or "Untitled"
        url = result.get("url") or ""
        content = result.get("content") or result.get("raw_content") or ""
        if content:
            chunks.append(f"[{idx}] {title}\nURL: {url}\n{content.strip()}")
    return "\n\n".join(chunks)[:MAX_EVIDENCE_CHARS]


def print_runtime_config():
    print("Verification config:", flush=True)
    print(f"  input: {INPUT_FILE}", flush=True)
    print(f"  output: {OUT_FILE}", flush=True)
    print(f"  judge model: {MODEL_ID}", flush=True)
    print(f"  use LLM verifier: {USE_LLM_VERIFIER}", flush=True)
    print(f"  batch size: {BATCH_SIZE}", flush=True)
    print(f"  max new tokens: {MAX_NEW_TOKENS}", flush=True)
    print(f"  max evidence chars: {MAX_EVIDENCE_CHARS}", flush=True)
    print(f"  rescue NEI with overlap: {RESCUE_NEI_WITH_OVERLAP}", flush=True)
    print(f"  support overlap threshold: {SUPPORT_OVERLAP_THRESHOLD}", flush=True)
    print(f"  cuda available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"  cuda device: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"  cuda capability: {torch.cuda.get_device_capability(0)}", flush=True)


def load_verifier():
    if not USE_LLM_VERIFIER:
        print("Skipping LLM verifier; using overlap heuristic only.", flush=True)
        return None, None

    print(f"Loading tokenizer: {MODEL_ID}", flush=True)
    tokenizer = prepare_tokenizer(
        AutoTokenizer.from_pretrained(
            MODEL_ID,
            **hf_token_kwargs(),
        )
    )
    print("Tokenizer loaded.", flush=True)

    kwargs = model_kwargs()
    visible_kwargs = {
        key: ("<set>" if key == "token" else str(value))
        for key, value in kwargs.items()
    }
    print(f"Loading model with kwargs: {visible_kwargs}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    model.eval()
    print("Model loaded and set to eval().", flush=True)
    return tokenizer, model


def main():
    print_runtime_config()
    tokenizer, model = load_verifier()

    data = load_json(INPUT_FILE)
    results = [{**row, "verification_results": []} for row in data]
    verification_rows = []

    for row_idx, row in enumerate(data):
        for item in row.get("evidence", []):
            fact = item.get("fact", "")
            evidence = evidence_text(item)
            verification_rows.append(
                {
                    "row_idx": row_idx,
                    "fact": fact,
                    "evidence_text": evidence,
                    "prompt": build_prompt(fact, evidence),
                    "num_evidence_results": len(item.get("results", [])),
                }
            )

    print(f"Prepared {len(verification_rows)} facts for verification.", flush=True)

    if not USE_LLM_VERIFIER:
        for item in verification_rows:
            verdict = heuristic_verdict(item["fact"], item["evidence_text"])
            results[item["row_idx"]]["verification_results"].append(
                {
                    "fact": item["fact"],
                    "num_evidence_results": item["num_evidence_results"],
                    **verdict,
                    "raw": "",
                }
            )
        save_json(OUT_FILE, results)
        print(f"Saved to {OUT_FILE}", flush=True)
        return

    for i in track(range(0, len(verification_rows), BATCH_SIZE), description="Verifying facts..."):
        batch = verification_rows[i : i + BATCH_SIZE]
        prompts = build_model_inputs(tokenizer, batch)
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
            verdict = normalize_verdict(
                completion,
                item["fact"],
                item["evidence_text"],
            )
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
