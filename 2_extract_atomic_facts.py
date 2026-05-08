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
INPUT_FILE = os.getenv("GENERATIONS_FILE", "outputs/generations.json")
OUT_FILE = os.getenv("ATOMIC_FACTS_FILE", "outputs/atomic_facts.json")
BATCH_SIZE = int(os.getenv("FACT_BATCH_SIZE", os.getenv("BATCH_SIZE", "2")))
MAX_NEW_TOKENS = int(os.getenv("FACT_MAX_NEW_TOKENS", "256"))


def build_prompt(text):
    return f"""Break the response into atomic factual claims.

Return a JSON list of strings only. If there are no factual claims, return [].

TEXT:
{text}
"""


def main():
    print(f"Loading fact extraction model: {MODEL_ID}")
    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(MODEL_ID))
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs())
    model.eval()

    generations = load_json(INPUT_FILE)
    results = []

    for i in track(range(0, len(generations), BATCH_SIZE), description="Extracting atomic facts..."):
        batch = generations[i : i + BATCH_SIZE]
        prompts = [build_prompt(row.get("output", "")) for row in batch]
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
            facts = parse_json_fragment(completion, [])
            if not isinstance(facts, list):
                facts = []
            facts = [str(fact).strip() for fact in facts if str(fact).strip()]
            results.append({**row, "atomic_facts": facts, "atomic_fact_raw": completion})

    save_json(OUT_FILE, results)
    print(f"Saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
