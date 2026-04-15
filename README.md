# Hugging Face CLI Writing Assistant

Small Python CLI app for generating text with Hugging Face, then saving results locally so you can list, update, and delete previous generations.

## What it does

- Generate text from a prompt (`generate`)
- Store every result in local JSON storage
- Show saved entries (`history`)
- Re-run generation for an existing record (`update`)
- Delete a saved record (`delete`)

## Requirements

- Python 3.11+
- A Hugging Face access token (`HF_TOKEN`)

## Installation

From the project root:

```bash
uv venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Create your `.env` file (or copy from `.env.example`) and set your token:

```bash
cp .env.example .env
```

Edit `.env`:

```env
HF_TOKEN=hf_your_token_here
HF_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
HF_PROVIDER=featherless-ai
```

`HF_MODEL_ID` is optional; if omitted, the default model above is used.
`HF_PROVIDER` is optional; use it when auto-routing fails for your account.

If `HF_TOKEN` is missing, commands that call the model will fail with:
`Error: HF_TOKEN not set in .env`

## How to run

Use the CLI through `main.py`:

```bash
python main.py --help
```

### 1) Generate text

```bash
python main.py generate "Write a short product description for a coffee mug."
```

Output includes:
- The saved record UUID (in brackets)
- The generated text

### 2) View history

```bash
python main.py history
```

Shows all saved records with:
- record id
- timestamp
- optional `(edited)` marker
- prompt preview

### 3) Update an existing record

Re-runs inference using the original prompt and overwrites the stored result:

```bash
python main.py update <record-uuid>
```

### 4) Delete a record

```bash
python main.py delete <record-uuid>
```

## Where data is stored

- Records are stored in `data/sandbox.json`
- A lock file is used to protect concurrent writes (`data/sandbox.json.lock`)

## Development checks

```bash
make lint
make typecheck
make test
```

(`make test` runs lint + typecheck in this project.)

## Notes and behavior

- Duplicate prompt submissions are cached by prompt hash. If a matching prompt already exists, the stored result is returned instead of making another model call.
- The app retries on temporary Hugging Face service unavailability (HTTP 503) with exponential backoff.
- If the model endpoint is unavailable (HTTP 404/410), the command raises a runtime error.

## Troubleshooting

- **`HF_TOKEN not set in .env`**
  - Ensure `.env` exists in project root and contains a valid `HF_TOKEN`.
- **`Record <uuid> not found.`**
  - Run `python main.py history` and copy a valid record id.
- **Invalid UUID on update/delete**
  - Confirm the value is a proper UUID string.
