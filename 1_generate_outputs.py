import os

import torch
from rich.progress import track
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from anchoreddecode import AnchoredDecodingFactory
from utils import (
    configure_torch,
    load_prompt_rows,
    model_kwargs,
    prepare_tokenizer,
    save_json,
    strip_prompt_from_outputs,
)

configure_torch()

PROMPT_FILE = os.getenv("PROMPT_FILE", "factuality_benchmark_prompts.json")
OUT_FILE = os.getenv("GENERATIONS_FILE", "outputs/generations.json")

NUM_PROMPTS = int(os.getenv("NUM_PROMPTS", "15"))
K_VALUES = [float(x) for x in os.getenv("K_VALUES", "0.1,0.5,1,2,4").split(",") if x]
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "128"))
BATCH_SIZE = int(os.getenv("GEN_BATCH_SIZE", os.getenv("BATCH_SIZE", "2")))

TINY_MODEL_ID = os.getenv("SAFE_MODEL_ID", "jacquelinehe/tinycomma-1.8b-llama3-tokenizer")
RISKY_MODEL_ID = os.getenv("RISKY_MODEL_ID", "meta-llama/Llama-3.1-8B")


def batched_generate(model, tokenizer, prompts):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    prompt_lengths = [inputs["input_ids"].shape[1]] * len(prompts)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    return strip_prompt_from_outputs(outputs, prompt_lengths, tokenizer)


def main():
    prompt_rows = load_prompt_rows(PROMPT_FILE)[:NUM_PROMPTS]
    prompts = [row["prompt"] for row in prompt_rows]

    print(f"Loading safe model: {TINY_MODEL_ID}")
    safe_tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(TINY_MODEL_ID))
    safe_model = AutoModelForCausalLM.from_pretrained(TINY_MODEL_ID, **model_kwargs())
    safe_model.eval()

    print(f"Loading risky model: {RISKY_MODEL_ID}")
    risky_tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(RISKY_MODEL_ID))
    risky_model = AutoModelForCausalLM.from_pretrained(RISKY_MODEL_ID, **model_kwargs())
    risky_model.eval()

    results = []

    for i in track(range(0, len(prompts), BATCH_SIZE), description="Generating baselines..."):
        batch_rows = prompt_rows[i : i + BATCH_SIZE]
        batch_prompts = [row["prompt"] for row in batch_rows]

        safe_outputs = batched_generate(safe_model, safe_tokenizer, batch_prompts)
        risky_outputs = batched_generate(risky_model, risky_tokenizer, batch_prompts)

        for row, safe_output, risky_output in zip(batch_rows, safe_outputs, risky_outputs):
            row_meta = {key: value for key, value in row.items() if key != "prompt"}
            results.append(
                {
                    **row_meta,
                    "prompt": row["prompt"],
                    "method": "tinycomma",
                    "ncr": 1.0,
                    "output": safe_output,
                }
            )
            results.append(
                {
                    **row_meta,
                    "prompt": row["prompt"],
                    "method": "llama3.1-8b",
                    "ncr": 0.0,
                    "output": risky_output,
                }
            )

    for k in K_VALUES:
        print(f"\nAnchored decoding k={k}")
        factory = AnchoredDecodingFactory.from_pretrained(
            safe_model=safe_model,
            risky_model=risky_model,
            tokenizer=safe_tokenizer,
            k_radius=k,
        )
        generation_config = GenerationConfig(
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=float(os.getenv("ANCHORED_TEMPERATURE", "0.7")),
            pad_token_id=safe_tokenizer.pad_token_id,
        )

        for row in track(prompt_rows, description=f"Generating anchored k={k}..."):
            with torch.inference_mode():
                output = factory.generate(text=row["prompt"], generation_config=generation_config)
            prompt_len = safe_tokenizer(row["prompt"], return_tensors="pt")["input_ids"].shape[1]
            completion = safe_tokenizer.decode(
                output.sequences[0][prompt_len:],
                skip_special_tokens=True,
            ).strip()
            row_meta = {key: value for key, value in row.items() if key != "prompt"}
            results.append(
                {
                    **row_meta,
                    "prompt": row["prompt"],
                    "method": "anchored",
                    "k": k,
                    "output": completion,
                }
            )

    save_json(OUT_FILE, results)
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
