import asyncio
from typing import Optional

from huggingface_hub import AsyncInferenceClient
from huggingface_hub.errors import HfHubHTTPError

MODEL_ID = 'meta-llama/Llama-3.2-3B-Instruct'
ENDPOINT_TYPE = 'text-generation'
MAX_NEW_TOKENS = 512
MAX_RETRIES = 5
BASE_DELAY_SECONDS = 1.0
HTTP_SERVICE_UNAVAILABLE = 503
NOT_FOUND_STATUSES = (404, 410)


def _get_status_code(exc: HfHubHTTPError) -> Optional[int]:
    return getattr(exc.response, 'status_code', None)


class HFClient:
    def __init__(self, token: str) -> None:
        self._client = AsyncInferenceClient(model=MODEL_ID, token=token)

    async def fetch_inference(self, prompt: str) -> str:
        delay = BASE_DELAY_SECONDS
        attempt = 0
        while attempt < MAX_RETRIES:
            try:
                return await self._call_model(prompt)
            except HfHubHTTPError as exc:
                delay = await self._handle_http_error(exc, attempt, delay)
            attempt += 1
        raise RuntimeError('Max retries exceeded')

    async def _call_model(self, prompt: str) -> str:
        raw_output = await self._client.text_generation(
            prompt,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        return str(raw_output)

    async def _handle_http_error(
        self,
        exc: HfHubHTTPError,
        attempt: int,
        delay: float,
    ) -> float:
        status = _get_status_code(exc)
        if status in NOT_FOUND_STATUSES:
            raise RuntimeError(f'Model unavailable (HTTP {status})') from exc
        if status == HTTP_SERVICE_UNAVAILABLE and attempt < MAX_RETRIES - 1:
            await asyncio.sleep(delay)
            return delay * 2
        raise exc
