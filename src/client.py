import time
from typing import Any, Optional, cast

from huggingface_hub import InferenceClient
from huggingface_hub.errors import BadRequestError, HfHubHTTPError

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
DEFAULT_FALLBACK_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ENDPOINT_TYPE = "text-generation"
MAX_NEW_TOKENS = 512
MAX_RETRIES = 2
BASE_DELAY_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 20.0
HTTP_SERVICE_UNAVAILABLE = 503
NOT_FOUND_STATUSES = (404, 410)


def _get_status_code(exc: HfHubHTTPError) -> Optional[int]:
    return getattr(exc.response, "status_code", None)


def _needs_chat_completion(exc: Exception) -> bool:
    return "supported task: conversational" in str(exc).lower()


class HFClient:
    def __init__(
        self,
        token: str,
        model_id: str = MODEL_ID,
        provider: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.provider = provider
        provider_ref = cast(Any, provider)
        self._sync_client = InferenceClient(
            model=model_id,
            provider=provider_ref,
            token=token,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        self._fallback_client = InferenceClient(
            model=DEFAULT_FALLBACK_MODEL_ID,
            provider=provider_ref,
            token=token,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

    def fetch_inference(self, prompt: str) -> str:
        delay = BASE_DELAY_SECONDS
        attempt = 0
        while attempt < MAX_RETRIES:
            try:
                return self._request_text_generation(prompt)
            except HfHubHTTPError as exc:
                delay = self._handle_http_error(exc, attempt, delay)
            except RuntimeError:
                if attempt >= MAX_RETRIES - 1:
                    raise
                time.sleep(delay)
                delay *= 2
            attempt += 1
        raise RuntimeError("Max retries exceeded")

    def _request_text_generation(self, prompt: str) -> str:
        try:
            raw_output = self._sync_client.text_generation(
                prompt,
                max_new_tokens=MAX_NEW_TOKENS,
            )
        except (BadRequestError, ValueError, StopIteration) as exc:
            return self._recover_from_text_generation_failure(prompt, exc)
        except TimeoutError as exc:
            raise RuntimeError(
                f"Inference timed out after {REQUEST_TIMEOUT_SECONDS:.0f}s",
            ) from exc
        return str(raw_output)

    def _recover_from_text_generation_failure(
        self,
        prompt: str,
        exc: Exception,
    ) -> str:
        chat_client = self._chat_client_for_text_generation_error(exc)
        if chat_client is not None:
            return self._call_chat_model(prompt, chat_client)
        if isinstance(exc, ValueError):
            raise RuntimeError(str(exc)) from exc
        raise exc

    def _chat_client_for_text_generation_error(
        self,
        exc: Exception,
    ) -> Optional[InferenceClient]:
        if isinstance(exc, StopIteration):
            return self._fallback_client
        if _needs_chat_completion(exc):
            return self._sync_client
        return None

    def _call_chat_model(self, prompt: str, client: InferenceClient) -> str:
        try:
            chat = client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_NEW_TOKENS,
            )
        except (HfHubHTTPError, TimeoutError) as exc:
            model_ref = self.model_id
            provider_ref = self.provider or "auto"
            raise RuntimeError(
                "Inference failed for both text-generation and conversational calls. "
                f"Model={model_ref}, Provider={provider_ref}.",
            ) from exc
        response_text = chat.choices[0].message.content or ""
        return str(response_text)

    def _handle_http_error(
        self,
        exc: HfHubHTTPError,
        attempt: int,
        delay: float,
    ) -> float:
        status = _get_status_code(exc)
        if status in NOT_FOUND_STATUSES:
            raise RuntimeError(f"Model unavailable (HTTP {status})") from exc
        if status == HTTP_SERVICE_UNAVAILABLE and attempt < MAX_RETRIES - 1:
            time.sleep(delay)
            return delay * 2
        raise exc
