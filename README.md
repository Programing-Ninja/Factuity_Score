# Factuality Pipeline

## Fresh environment

Use Python 3.10 or 3.11 on the HPC when possible; GPU libraries are usually less painful there than on newer Python releases.

```bash
cd Project/Factuality
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
cp .env.example .env
```

Fill `TAVILY_API_KEY` in `.env`. If the Llama model is gated, also log in with:

```bash
huggingface-cli login
```

Do not upload a filled `.env` file to shared storage. Create or edit it on the HPC.

## Run everything

```bash
python run_pipeline.py
```

Outputs are written to `Project/Factuality/outputs`.

## Upload contents

Upload the `Project/Factuality` directory, excluding `.env`, `.venv`, `outputs`, and `__pycache__`.

## Useful GPU settings

The default settings use 4-bit loading and small batches for lower-memory GPUs:

```bash
QUANTIZATION=4bit
BATCH_SIZE=2
NUM_PROMPTS=15
PROMPT_SAMPLE_MODE=stratified_random
PROMPT_SEED=42
```

On a high-memory GPU, use full precision weights with:

```bash
QUANTIZATION=none python run_pipeline.py
```
