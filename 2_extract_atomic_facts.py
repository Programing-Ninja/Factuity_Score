import os
import json
import re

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
INPUT_FILE = os.getenv("GENERATIONS_FILE", "outputs/generations.json")
OUT_FILE = os.getenv("ATOMIC_FACTS_FILE", "outputs/atomic_facts.json")
BATCH_SIZE = int(os.getenv("FACT_BATCH_SIZE", os.getenv("BATCH_SIZE", "2")))
MAX_NEW_TOKENS = int(os.getenv("FACT_MAX_NEW_TOKENS", "256"))

NON_FACT_STARTS = {
    "analyze",
    "compare",
    "describe",
    "discuss",
    "explain",
    "explore",
    "evaluate",
    "highlight",
    "include",
    "list",
    "mention",
    "provide",
    "summarize",
    "write",
}

BAD_END_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "with",
}


def build_prompt(text):
    return f"""You are an information extraction system.

Break the TEXT into atomic factual claims.
Return only a JSON list of strings.
Each string must be one factual claim copied or minimally rewritten from the TEXT.
Do not answer, summarize, explain, or continue the TEXT.
If there are no factual claims, return [].

TEXT:
{text}
"""


def build_model_inputs(tokenizer, texts):
    prompts = [build_prompt(text) for text in texts]
    if getattr(tokenizer, "chat_template", None):
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "Return only valid JSON. No prose outside JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
    return prompts


def clean_fact(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = text.strip(" -•*0123456789.)(").strip()
    return text


def is_likely_fact(text):
    text = clean_fact(text)
    if len(text.split()) < 4:
        return False
    if text.endswith("?"):
        return False
    first_word = text.split()[0].lower().strip(":,")
    if first_word in NON_FACT_STARTS:
        return False
    last_word = text.rstrip(".!?").split()[-1].lower().strip(":,")
    if last_word in BAD_END_WORDS:
        return False
    if text.lower().startswith(("return json", "text:", "example:", "fact:")):
        return False
    return True


def sentence_fallback(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text or text == "[EMPTY_GENERATION]":
        return []

    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    facts = []
    seen = set()

    for piece in pieces:
        for clause in re.split(r";\s+", piece):
            fact = clean_fact(clause)
            if not fact:
                continue
            if fact[-1] not in ".!?":
                fact = f"{fact}."
            key = fact.lower()
            if key not in seen and is_likely_fact(fact):
                facts.append(fact)
                seen.add(key)

    return facts


def normalize_facts(parsed):
    if not isinstance(parsed, list):
        return []

    facts = []
    seen = set()
    for item in parsed:
        fact = clean_fact(item)
        if fact and fact[-1] not in ".!?":
            fact = f"{fact}."
        key = fact.lower()
        if key not in seen and is_likely_fact(fact):
            facts.append(fact)
            seen.add(key)
    return facts


def main():
    print(f"Loading fact extraction model: {MODEL_ID}")
    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(MODEL_ID))
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs())
    model.eval()

    generations = load_json(INPUT_FILE)
    results = []

    for i in track(range(0, len(generations), BATCH_SIZE), description="Extracting atomic facts..."):
        batch = generations[i : i + BATCH_SIZE]
        source_texts = [row.get("output", "") for row in batch]
        prompts = build_model_inputs(tokenizer, source_texts)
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

        for row, completion in zip(batch, completions):
            parsed = parse_json_fragment(completion, [])
            facts = normalize_facts(parsed)
            extraction_method = "model_json"

            if not facts:
                facts = sentence_fallback(row.get("output", ""))
                extraction_method = "sentence_fallback"

            results.append(
                {
                    **row,
                    "atomic_facts": facts,
                    "atomic_fact_raw": json.dumps(facts, ensure_ascii=False),
                    "atomic_fact_model_raw": completion,
                    "atomic_fact_extraction_method": extraction_method,
                }
            )

    save_json(OUT_FILE, results)
    print(f"Saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
