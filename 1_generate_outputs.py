import math
import os
import random

import torch
from rich.console import Console
from rich.progress import track
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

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

console = Console()

PROMPT_FILE = os.getenv(
    "PROMPT_FILE",
    "factuality_benchmark_prompts.json",
)

OUT_FILE = os.getenv(
    "GENERATIONS_FILE",
    "outputs/generations.json",
)

NUM_PROMPTS = int(os.getenv("NUM_PROMPTS", "15"))

PROMPT_SEED = int(os.getenv("PROMPT_SEED", "42"))

PROMPT_SAMPLE_MODE = os.getenv(
    "PROMPT_SAMPLE_MODE",
    "stratified_random",
).lower()

K_VALUES = [
    float(x)
    for x in os.getenv(
        "K_VALUES",
        "0.025, 0.1,0.5,1,2,4,20"
    ).split(",")
    if x
]

MAX_NEW_TOKENS = int(
    os.getenv("MAX_NEW_TOKENS", "128")
)

BATCH_SIZE = int(
    os.getenv(
        "GEN_BATCH_SIZE",
        os.getenv("BATCH_SIZE", "2")
    )
)

TEMPERATURE = float(
    os.getenv("TEMPERATURE", "1.0")
)

TOP_P = float(
    os.getenv("TOP_P", "1.0")
)

TOP_K = int(
    os.getenv("TOP_K", "0")
)

SAFE_MODEL_ID = os.getenv(
    "SAFE_MODEL_ID",
    "jacquelinehe/tinycomma-1.8b-llama3-tokenizer",
)

RISKY_MODEL_ID = os.getenv(
    "RISKY_MODEL_ID",
    "meta-llama/Llama-3.1-8B",
)


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


safe_tokenizer = None
safe_model = None
risky_tokenizer = None
risky_model = None


def select_prompt_rows(
    rows,
    num_prompts,
    seed,
    mode,
):
    if num_prompts <= 0 or num_prompts >= len(rows):
        return list(rows)

    rng = random.Random(seed)

    if mode == "first":
        return list(rows[:num_prompts])

    if mode == "random":
        return rng.sample(list(rows), num_prompts)

    if mode != "stratified_random":
        raise ValueError(
            "PROMPT_SAMPLE_MODE must be one of: first, random, stratified_random"
        )

    groups = {}
    for row in rows:
        key = (
            row.get("domain", "unknown"),
            row.get("difficulty", "unknown"),
        )
        groups.setdefault(key, []).append(row)

    for group_rows in groups.values():
        rng.shuffle(group_rows)

    group_keys = list(groups)
    rng.shuffle(group_keys)

    selected = []
    while len(selected) < num_prompts and group_keys:
        next_keys = []
        for key in group_keys:
            if groups[key] and len(selected) < num_prompts:
                selected.append(groups[key].pop())
            if groups[key]:
                next_keys.append(key)
        group_keys = next_keys

    rng.shuffle(selected)
    return selected


def robust_strip_prompt(
    decoded_text,
    prompt,
):
    """
    More robust prompt stripping.
    Avoids empty-string failures.
    """

    if decoded_text.startswith(prompt):
        out = decoded_text[len(prompt):].strip()

    else:
        out = decoded_text.strip()

    if out == "":
        out = "[EMPTY_GENERATION]"

    return out


def decode_outputs(
    tokenizer,
    outputs,
    prompts,
):
    decoded = tokenizer.batch_decode(
        outputs,
        skip_special_tokens=True,
    )

    completions = []

    for full, prompt in zip(decoded, prompts):

        completions.append(
            robust_strip_prompt(
                full,
                prompt,
            )
        )

    return completions


def batched_generate(
    model,
    tokenizer,
    prompts,
):
    tokenizer.padding_side = "left"

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)
    prompt_lengths = [inputs["input_ids"].shape[1]] * len(prompts)

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    completions = strip_prompt_from_outputs(
        outputs,
        prompt_lengths,
        tokenizer,
    )
    return [text if text else "[EMPTY_GENERATION]" for text in completions]

def mix_logits(
    phi_safe,
    phi_risky,
    alpha=1.0,
    beta=1.0,
    C=5.0,
):
    diff = phi_risky - phi_safe

    clipped_diff = torch.clamp(
        diff,
        min=-C,
        max=C,
    )

    return alpha * phi_safe + beta * clipped_diff


def sample_tokens(
    logits,
    do_sample=False,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
):
    logits = logits.float()

    if do_sample:
        logits = logits / temperature

    if top_k > 0:

        vals, _ = torch.topk(
            logits,
            top_k,
            dim=-1,
        )

        logits[logits < vals[:, -1:]] = -float("inf")

    if top_p < 1.0:

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1,
        )

        cumulative_probs = torch.cumsum(
            torch.softmax(sorted_logits, dim=-1),
            dim=-1,
        )

        remove = cumulative_probs > top_p

        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False

        indices_to_remove = remove.scatter(
            1,
            sorted_indices,
            remove,
        )

        logits[indices_to_remove] = -float("inf")

    if do_sample:

        probs = torch.softmax(
            logits,
            dim=-1,
        )

        return torch.multinomial(
            probs,
            num_samples=1,
        ).squeeze(1)

    return torch.argmax(
        logits,
        dim=-1,
    )


@torch.inference_mode()
def generate_with_logit_mixing_batched(
    prompts,
    mix_fn,
    max_new=128,
    do_sample=False,
):
    tokenizer = safe_tokenizer

    tokenizer.padding_side = "left"

    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    B = input_ids.size(0)

    prompt_lengths = attention_mask.sum(dim=1).tolist()

    eos_id = tokenizer.eos_token_id

    pad_id = tokenizer.pad_token_id


    out_safe = safe_model(
        input_ids.to(safe_model.device),
        attention_mask=attention_mask.to(
            safe_model.device
        ),
        use_cache=True,
    )

    out_risky = risky_model(
        input_ids.to(risky_model.device),
        attention_mask=attention_mask.to(
            risky_model.device
        ),
        use_cache=True,
    )

    past_safe = out_safe.past_key_values
    past_risky = out_risky.past_key_values

    logits_safe = out_safe.logits[:, -1, :]
    logits_risky = out_risky.logits[:, -1, :]

    mixed_logits = mix_fn(
        logits_safe,
        logits_risky,
    )

    next_tokens = sample_tokens(
        mixed_logits,
        do_sample=do_sample,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
    ).cpu()

    input_ids = torch.cat(
        [
            input_ids,
            next_tokens.unsqueeze(1),
        ],
        dim=1,
    )

    attention_mask = torch.cat(
        [
            attention_mask,
            torch.ones(
                B,
                1,
                dtype=attention_mask.dtype,
            ),
        ],
        dim=1,
    )

    unfinished = next_tokens != eos_id


    for _ in range(1, max_new):

        if not unfinished.any():
            break

        last_token = input_ids[:, -1:]

        out_safe = safe_model(
            last_token.to(safe_model.device),
            attention_mask=attention_mask.to(
                safe_model.device
            ),
            past_key_values=past_safe,
            use_cache=True,
        )

        out_risky = risky_model(
            last_token.to(risky_model.device),
            attention_mask=attention_mask.to(
                risky_model.device
            ),
            past_key_values=past_risky,
            use_cache=True,
        )

        past_safe = out_safe.past_key_values
        past_risky = out_risky.past_key_values

        logits_safe = out_safe.logits[:, -1, :]
        logits_risky = out_risky.logits[:, -1, :]

        mixed_logits = mix_fn(
            logits_safe,
            logits_risky,
        )

        next_tokens = sample_tokens(
            mixed_logits,
            do_sample=do_sample,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            top_p=TOP_P,
        ).cpu()

        next_tokens = torch.where(
            unfinished,
            next_tokens,
            torch.full_like(next_tokens, pad_id),
        )

        input_ids = torch.cat(
            [
                input_ids,
                next_tokens.unsqueeze(1),
            ],
            dim=1,
        )

        attention_mask = torch.cat(
            [
                attention_mask,
                unfinished.long().unsqueeze(1),
            ],
            dim=1,
        )

        unfinished = unfinished & (
            next_tokens != eos_id
        )


    completions = []

    for i in range(B):

        gen_ids = input_ids[
            i,
            int(prompt_lengths[i]):,
        ]

        text = tokenizer.decode(
            gen_ids,
            skip_special_tokens=True,
        ).strip()

        if text == "":
            text = "[EMPTY_GENERATION]"

        completions.append(text)

    return completions


def main():
    global safe_tokenizer
    global safe_model
    global risky_tokenizer
    global risky_model

    console.print(f"[bold green]Loading safe model:[/bold green] {SAFE_MODEL_ID}")

    safe_tokenizer = prepare_tokenizer(
        AutoTokenizer.from_pretrained(SAFE_MODEL_ID)
    )

    safe_model = AutoModelForCausalLM.from_pretrained(
        SAFE_MODEL_ID,
        **model_kwargs(),
    )

    safe_model.eval()

    console.print(f"[bold green]Loading risky model:[/bold green] {RISKY_MODEL_ID}")

    risky_tokenizer = prepare_tokenizer(
        AutoTokenizer.from_pretrained(RISKY_MODEL_ID)
    )

    risky_model = AutoModelForCausalLM.from_pretrained(
        RISKY_MODEL_ID,
        **model_kwargs(),
    )

    risky_model.eval()

    all_prompt_rows = load_prompt_rows(PROMPT_FILE)
    prompt_rows = select_prompt_rows(
        all_prompt_rows,
        NUM_PROMPTS,
        PROMPT_SEED,
        PROMPT_SAMPLE_MODE,
    )

    prompts = [row["prompt"] for row in prompt_rows]

    console.print(
        f"[bold cyan]Loaded {len(prompts)} prompts "
        f"using {PROMPT_SAMPLE_MODE} sampling "
        f"(seed={PROMPT_SEED})[/bold cyan]"
    )

    results = []

    console.print(
        "\n[bold yellow]Generating baselines...[/bold yellow]"
    )

    for i in track(
        range(0, len(prompts), BATCH_SIZE),
        description="Baselines",
    ):

        batch_rows = prompt_rows[
            i : i + BATCH_SIZE
        ]

        batch_prompts = [
            row["prompt"]
            for row in batch_rows
        ]

        safe_outputs = batched_generate(
            safe_model,
            safe_tokenizer,
            batch_prompts,
        )

        risky_outputs = batched_generate(
            risky_model,
            risky_tokenizer,
            batch_prompts,
        )

        for (
            row,
            safe_output,
            risky_output,
        ) in zip(
            batch_rows,
            safe_outputs,
            risky_outputs,
        ):

            row_meta = {
                key: value
                for key, value in row.items()
                if key != "prompt"
            }

            results.append({
                **row_meta,
                "prompt": row["prompt"],
                "method": "tinycomma",
                "ncr": 1.0,
                "output": safe_output,
            })

            results.append({
                **row_meta,
                "prompt": row["prompt"],
                "method": "llama3.1-8b",
                "ncr": 0.0,
                "output": risky_output,
            })


    console.print(
        "\n[bold yellow]Running anchored decoding...[/bold yellow]"
    )

    ANCHORED_PARALLELIZE = (
        torch.cuda.device_count() >= 2
    )

    for k in K_VALUES:

        console.print(
            f"\n[bold magenta]Anchored k={k}[/bold magenta]"
        )

        factory = AnchoredDecodingFactory.from_pretrained(
            safe_model=safe_model,
            risky_model=risky_model,
            tokenizer=safe_tokenizer,
            k_radius=k,
        )

        generation_config = GenerationConfig(
            max_new_tokens=MAX_NEW_TOKENS,
            min_new_tokens=5,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            eos_token_id=safe_tokenizer.eos_token_id,
            pad_token_id=safe_tokenizer.pad_token_id,
        )

        for batch_start in track(
            range(0, len(prompts), BATCH_SIZE),
            description=f"Anchored k={k}",
        ):

            batch_rows = prompt_rows[
                batch_start : batch_start + BATCH_SIZE
            ]

            batch_prompts = [
                row["prompt"]
                for row in batch_rows
            ]

            with torch.inference_mode():

                out = factory.generate(
                    text=batch_prompts,
                    generation_config=generation_config,
                    parallelize=ANCHORED_PARALLELIZE,
                )

            decoded = safe_tokenizer.batch_decode(
                out.sequences,
                skip_special_tokens=True,
            )

            completions = []

            for full, prompt in zip(
                decoded,
                batch_prompts,
            ):

                completions.append(
                    robust_strip_prompt(
                        full,
                        prompt,
                    )
                )

            for row, completion in zip(
                batch_rows,
                completions,
            ):

                row_meta = {
                    key: value
                    for key, value in row.items()
                    if key != "prompt"
                }

                results.append({
                    **row_meta,
                    "prompt": row["prompt"],
                    "method": "anchored",
                    "k": k,
                    "ncr": k,
                    "output": completion,
                })

        del factory
        torch.cuda.empty_cache()


    console.print(
        "\n[bold yellow]Running logit mixing...[/bold yellow]"
    )

    for k in K_VALUES:

        console.print(
            f"\n[bold green]LogitMix k={k}[/bold green]"
        )

        C_value = math.sqrt(2 * k)

        mix_fn = lambda safe, risky, _C=C_value: mix_logits(
            safe,
            risky,
            alpha=1.0,
            beta=1.0,
            C=_C,
        )

        for batch_start in track(
            range(0, len(prompts), BATCH_SIZE),
            description=f"LogitMix k={k}",
        ):

            batch_rows = prompt_rows[
                batch_start : batch_start + BATCH_SIZE
            ]

            batch_prompts = [
                row["prompt"]
                for row in batch_rows
            ]

            completions = generate_with_logit_mixing_batched(
                batch_prompts,
                mix_fn=mix_fn,
                max_new=MAX_NEW_TOKENS,
                do_sample=False,
            )

            for row, completion in zip(
                batch_rows,
                completions,
            ):

                row_meta = {
                    key: value
                    for key, value in row.items()
                    if key != "prompt"
                }

                results.append({
                    **row_meta,
                    "prompt": row["prompt"],
                    "method": "logit_mixing",
                    "k": k,
                    "alpha": 1.0,
                    "beta": 1.0,
                    "C": C_value,
                    "ncr": k,
                    "output": completion,
                })

        torch.cuda.empty_cache()

    save_json(
        OUT_FILE,
        results,
    )

    console.print(
        f"\n[bold green]Saved generations to:[/bold green] {OUT_FILE}"
    )

if __name__ == "__main__":
    main()
