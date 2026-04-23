import os
from typing import Annotated, Optional
from uuid import UUID

import typer
from dotenv import load_dotenv

from src.client import HFClient, MODEL_ID as DEFAULT_MODEL_ID
from src.models import Entry
from src.service import InferenceOrchestrator
from src.storage import SandboxStorage

load_dotenv()

app = typer.Typer(help="AI Writing Assistant powered by Hugging Face.")

PROMPT_PREVIEW_LENGTH = 80


def _build_service() -> InferenceOrchestrator:
    token = os.environ.get("HF_TOKEN", "")
    model_id = os.environ.get("HF_MODEL_ID", DEFAULT_MODEL_ID)
    provider = os.environ.get("HF_PROVIDER")
    if not token:
        typer.echo("Error: HF_TOKEN not set in .env", err=True)
        raise typer.Exit(code=1)
    return InferenceOrchestrator(
        client=HFClient(token=token, model_id=model_id, provider=provider),
        storage=SandboxStorage(),
    )


def _print_entry(entry: Entry) -> None:
    edited_flag = " (edited)" if entry.metadata.edited else ""
    entry_id = entry.id
    timestamp = entry.timestamp.isoformat()
    prompt_preview = entry.prompt[:PROMPT_PREVIEW_LENGTH]
    typer.echo(f"[{entry_id}] {timestamp}{edited_flag}\n  {prompt_preview}")


def _find_entry(entries: list[Entry], record_id: str) -> Optional[Entry]:
    for entry in entries:
        if str(entry.id) == record_id:
            return entry
    return None


@app.command()
def generate(
    prompt: Annotated[str, typer.Argument(help="Text prompt to send to the model.")],
) -> None:
    """Generate text and save result to the sandbox."""
    try:
        entry = _build_service().generate_entry(prompt)
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"[{entry.id}]")
    typer.echo(entry.api_result)


@app.command()
def history() -> None:
    """List all saved entries."""
    entries = SandboxStorage().find_all()
    if not entries:
        typer.echo("No entries found.")
        return
    for entry in entries:
        _print_entry(entry)


@app.command()
def update(
    record_id: Annotated[str, typer.Argument(help="UUID of the record to update.")],
) -> None:
    """Re-run a record's prompt through the model and update its result."""
    storage = SandboxStorage()
    target = _find_entry(storage.find_all(), record_id)
    if target is None:
        typer.echo(f"Record {record_id} not found.", err=True)
        raise typer.Exit(code=1)

    try:
        updated = _build_service().regenerate_record(target.id, target.prompt)
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Updated [{updated.id}]")
    typer.echo(updated.api_result)


@app.command()
def delete(
    record_id: Annotated[str, typer.Argument(help="UUID of the record to delete.")],
) -> None:
    """Delete a record from history."""
    try:
        uid = UUID(record_id)
    except ValueError:
        typer.echo(f"Invalid UUID: {record_id}", err=True)
        raise typer.Exit(code=1)

    if SandboxStorage().delete_record(uid):
        typer.echo(f"Deleted {record_id}")
    else:
        typer.echo(f"Record {record_id} not found.", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
