import importlib.util
import json
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn
)

console = Console()

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "outputs"

load_dotenv(BASE_DIR / ".env")


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def configure_torch():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def get_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


def get_attention_kwargs():
    requested = os.getenv("ATTN_IMPLEMENTATION", "auto").lower()
    if requested == "none":
        return {}
    if requested in {"flash_attention_2", "sdpa", "eager"}:
        return {"attn_implementation": requested}
    if importlib.util.find_spec("flash_attn") is not None:
        return {"attn_implementation": "flash_attention_2"}
    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        return {"attn_implementation": "sdpa"}
    return {}


def get_quantization_config():
    if not torch.cuda.is_available():
        return None

    quantization = os.getenv("QUANTIZATION", "4bit").lower()
    if quantization in {"none", "false", "0", "fp16"}:
        return None
    if quantization != "4bit":
        raise ValueError("QUANTIZATION must be '4bit' or 'none'.")

    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=get_dtype(),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def hf_token_kwargs():
    kwargs = {}
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        kwargs["token"] = token
    if os.getenv("HF_LOCAL_FILES_ONLY", "false").lower() in {"1", "true", "yes"}:
        kwargs["local_files_only"] = True
    return kwargs


def model_kwargs():
    kwargs = {
        "device_map": "auto" if torch.cuda.is_available() else None,
        **get_attention_kwargs(),
        **hf_token_kwargs(),
    }
    quantization_config = get_quantization_config()
    if quantization_config is None:
        kwargs["torch_dtype"] = get_dtype()
    else:
        kwargs["quantization_config"] = quantization_config
    return {key: value for key, value in kwargs.items() if value is not None}


def prepare_tokenizer(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_json(path):
    with open(resolve_path(path), encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with open(resolved, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_prompt_rows(path):
    raw = load_json(path)
    if isinstance(raw, dict) and "prompts" in raw:
        raw = raw["prompts"]
    rows = []
    for idx, item in enumerate(raw):
        if isinstance(item, str):
            rows.append({"prompt_id": idx, "prompt": item})
        elif isinstance(item, dict) and "prompt" in item:
            rows.append({**item, "prompt_id": item.get("prompt_id", idx)})
        else:
            raise ValueError(f"Prompt row {idx} must be a string or an object with a 'prompt' key.")
    return rows


def parse_json_fragment(text, fallback):
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[idx:])
            return parsed
        except json.JSONDecodeError:
            continue
    return fallback


def strip_prompt_from_outputs(outputs, prompt_lengths, tokenizer):
    completions = []
    for output_ids, prompt_len in zip(outputs, prompt_lengths):
        new_tokens = output_ids[prompt_len:]
        completions.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return completions


def get_progress():

    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )
