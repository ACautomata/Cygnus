"""Generation port and an OpenAI-compatible HTTP adapter.

The port keeps the evaluation use case independent of vLLM. The production
adapter uses only the standard library, so importing it never pulls in vLLM,
torch, or a GPU runtime.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class GenerationRequest:
    messages: tuple[ChatMessage, ...]
    temperature: float = 0.0
    max_tokens: int = 4096
    continue_final_message: bool = False
    seed: int | None = 42


@dataclass(frozen=True)
class GenerationResponse:
    text: str


class Generator(Protocol):
    """Boundary implemented by the serving adapter and by test doubles."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Return one completion for the request."""


class OpenAICompatibleGenerator:
    """Calls a vLLM/OpenAI-compatible ``/v1/chat/completions`` endpoint.

    ``base_url`` includes the API version, for example
    ``http://127.0.0.1:8000/v1``. ``model`` must match the name the server
    exposes (``--served-model-name`` when serving).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 3600.0,
        api_key: str = "dummy",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.continue_final_message:
            payload["continue_final_message"] = True

        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                http_request, timeout=self.timeout_seconds
            ) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"generation request failed with HTTP {error.code}: {detail}"
            ) from error

        try:
            return GenerationResponse(
                text=response_payload["choices"][0]["message"]["content"]
            )
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                f"unexpected generation response: {response_payload!r}"
            ) from error
