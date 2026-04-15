import json
from pathlib import Path
from typing import Optional
from uuid import UUID

from filelock import FileLock

from src.models import Entry

SANDBOX_PATH = Path('data/sandbox.json')


def _load_records(path: Path) -> list[dict]:  # type: ignore[type-arg]
    return json.loads(path.read_text(encoding='utf-8'))  # type: ignore[no-any-return]


def _save_records(path: Path, records: list[dict]) -> None:  # type: ignore[type-arg]
    path.write_text(json.dumps(records, indent=2), encoding='utf-8')


class SandboxStorage:
    def __init__(self, path: Path = SANDBOX_PATH) -> None:
        self._path = path
        self._lock = FileLock(f'{path}.lock')
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.write_text('[]', encoding='utf-8')

    def find_all(self) -> list[Entry]:
        with self._lock:
            return [Entry.model_validate(rec) for rec in _load_records(self._path)]

    def find_by_prompt(self, prompt_hash: str) -> Optional[Entry]:
        with self._lock:
            for rec in _load_records(self._path):
                if rec['prompt_hash'] == prompt_hash:
                    return Entry.model_validate(rec)
        return None

    def create_record(self, entry: Entry) -> Entry:
        with self._lock:
            records = _load_records(self._path)
            records.append(json.loads(entry.model_dump_json(by_alias=True)))
            _save_records(self._path, records)
        return entry

    def update_record(self, record_id: UUID, new_api_result: str) -> Optional[Entry]:
        with self._lock:
            records = _load_records(self._path)
            for rec in records:
                if rec['id'] == str(record_id):
                    rec['result'] = new_api_result
                    rec['metadata']['edited'] = True
                    updated = Entry.model_validate(rec)
                    _save_records(self._path, records)
                    return updated
        return None

    def delete_record(self, record_id: UUID) -> bool:
        with self._lock:
            records = _load_records(self._path)
            filtered = [rec for rec in records if rec['id'] != str(record_id)]
            if len(filtered) == len(records):
                return False
            _save_records(self._path, filtered)
        return True
