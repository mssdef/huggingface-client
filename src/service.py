import hashlib
from datetime import datetime, timezone
from uuid import UUID, uuid4

from src.client import HFClient
from src.models import Entry, Metadata
from src.storage import SandboxStorage

MODEL_ID = 'meta-llama/Llama-3.2-3B-Instruct'
ENDPOINT_TYPE = 'text-generation'
MIN_RESULT_LENGTH = 10
GARBAGE_TOKENS = frozenset(('<|endoftext|>', '[ERROR]'))


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def _is_garbage_token_present(text: str) -> bool:
    return any(token in text for token in GARBAGE_TOKENS)


def _validate_response(text: str) -> None:
    if len(text.strip()) <= MIN_RESULT_LENGTH:
        raise ValueError(f'Response too short ({len(text.strip())} chars)')
    if _is_garbage_token_present(text):
        raise ValueError('Garbage token detected in model response')


class AIService:
    def __init__(self, client: HFClient, storage: SandboxStorage) -> None:
        self._client = client
        self._storage = storage

    async def process_request(self, prompt: str) -> Entry:
        phash = _prompt_hash(prompt)
        cached = self._storage.find_by_prompt(phash)
        if cached is not None:
            return cached

        raw_output = await self._client.fetch_inference(prompt)
        _validate_response(raw_output)

        entry = Entry(
            id=uuid4(),
            model_id=MODEL_ID,
            endpoint_type=ENDPOINT_TYPE,
            prompt=prompt,
            prompt_hash=phash,
            api_result=raw_output,
            timestamp=datetime.now(timezone.utc),
            metadata=Metadata(),
        )
        return self._storage.create_record(entry)

    async def refresh_record(self, record_id: UUID, prompt: str) -> Entry:
        raw_output = await self._client.fetch_inference(prompt)
        _validate_response(raw_output)

        updated = self._storage.update_record(record_id, raw_output)
        if updated is None:
            raise ValueError(f'Record {record_id} not found')
        return updated
