import unittest
import importlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

PROMPT = "Write a short product description for a coffee mug."
TOKEN = "hf_test_token"


def _chat_response(text: str) -> SimpleNamespace:
    message = SimpleNamespace(content=text)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


def _load_hf_client() -> type:
    try:
        return importlib.import_module("src.client").HFClient
    except ModuleNotFoundError as exc:
        if exc.name != "huggingface_hub":
            raise
    fake_hf_hub = types.ModuleType("huggingface_hub")
    fake_hf_hub_errors = types.ModuleType("huggingface_hub.errors")

    class _FakeInferenceClient:  # pragma: no cover
        pass

    class _FakeHfHubHTTPError(Exception):
        def __init__(self, response: object = None) -> None:
            self.response = response
            super().__init__("fake hf hub http error")

    class _FakeBadRequestError(_FakeHfHubHTTPError):
        pass

    fake_hf_hub.InferenceClient = _FakeInferenceClient
    fake_hf_hub_errors.HfHubHTTPError = _FakeHfHubHTTPError
    fake_hf_hub_errors.BadRequestError = _FakeBadRequestError

    with patch.dict(
        sys.modules,
        {
            "huggingface_hub": fake_hf_hub,
            "huggingface_hub.errors": fake_hf_hub_errors,
        },
    ):
        sys.modules.pop("src.client", None)
        return importlib.import_module("src.client").HFClient


HFClient = _load_hf_client()


class HFClientSmokeTest(unittest.TestCase):
    def test_text_generation_success(self) -> None:
        primary_client = MagicMock()
        fallback_client = MagicMock()
        primary_client.text_generation.return_value = "ok"

        with patch(
            "src.client.InferenceClient",
            side_effect=[primary_client, fallback_client],
        ):
            client = HFClient(token=TOKEN)
            result = client.fetch_inference(PROMPT)

        self.assertEqual(result, "ok")
        primary_client.text_generation.assert_called_once()
        fallback_client.chat_completion.assert_not_called()

    def test_conversational_fallback_on_task_mismatch(self) -> None:
        primary_client = MagicMock()
        fallback_client = MagicMock()
        primary_client.text_generation.side_effect = ValueError(
            "Supported task: conversational",
        )
        primary_client.chat_completion.return_value = _chat_response("chat ok")

        with patch(
            "src.client.InferenceClient",
            side_effect=[primary_client, fallback_client],
        ):
            client = HFClient(token=TOKEN)
            result = client.fetch_inference(PROMPT)

        self.assertEqual(result, "chat ok")
        primary_client.chat_completion.assert_called_once()
        fallback_client.chat_completion.assert_not_called()

    def test_stop_iteration_uses_fallback_model_chat(self) -> None:
        primary_client = MagicMock()
        fallback_client = MagicMock()
        primary_client.text_generation.side_effect = StopIteration()
        fallback_client.chat_completion.return_value = _chat_response("fallback ok")

        with patch(
            "src.client.InferenceClient",
            side_effect=[primary_client, fallback_client],
        ):
            client = HFClient(token=TOKEN)
            result = client.fetch_inference(PROMPT)

        self.assertEqual(result, "fallback ok")
        fallback_client.chat_completion.assert_called_once()

    def test_timeout_returns_clear_error(self) -> None:
        primary_client = MagicMock()
        fallback_client = MagicMock()
        primary_client.text_generation.side_effect = TimeoutError()

        with (
            patch(
                "src.client.InferenceClient",
                side_effect=[primary_client, fallback_client],
            ),
            patch("src.client.time.sleep"),
        ):
            client = HFClient(token=TOKEN)
            with self.assertRaises(RuntimeError) as exc:
                client.fetch_inference(PROMPT)

        self.assertIn("timed out", str(exc.exception).lower())

    def test_unexpected_chat_error_is_not_wrapped(self) -> None:
        primary_client = MagicMock()
        fallback_client = MagicMock()
        primary_client.text_generation.side_effect = ValueError(
            "Supported task: conversational",
        )
        primary_client.chat_completion.side_effect = TypeError("bad payload")

        with patch(
            "src.client.InferenceClient",
            side_effect=[primary_client, fallback_client],
        ):
            client = HFClient(token=TOKEN)
            with self.assertRaises(TypeError):
                client.fetch_inference(PROMPT)


if __name__ == "__main__":
    unittest.main()
