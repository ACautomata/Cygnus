"""Generation port and an OpenAI-compatible HTTP adapter.

The port keeps the evaluation use case independent of vLLM. The production
adapter uses only the standard library, so importing it never pulls in vLLM,
torch, or a GPU runtime.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence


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
    finish_reason: str | None = None


class Generator(Protocol):
    """Boundary implemented by the serving adapter and by test doubles."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Return one completion for the request."""


class OpenAICompatibleGenerator:
    """Calls a vLLM/OpenAI-compatible ``/v1/chat/completions`` endpoint.

    ``base_url`` includes the API version, for example
    ``http://127.0.0.1:8000/v1``. ``model`` must match the name the server
    exposes (``--served-model-name`` when serving).

    Transient endpoint failures are retried before raising: HTTP
    408/409/425/429/5xx responses (server overload), and connection or
    timeout errors (network blips). Each retry waits ``retry_backoff_seconds``
    longer than the previous one; non-transient failures such as HTTP 400 or
    401 raise immediately. ``max_attempts`` counts the initial try.
    """

    TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 3600.0,
        api_key: str = "dummy",
        max_attempts: int = 3,
        retry_backoff_seconds: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key
        self.max_attempts = max(0, int(max_attempts))
        self.retry_backoff_seconds = float(retry_backoff_seconds)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        payload = self._payload(request)
        attempt = 1
        while True:
            try:
                return self._post(payload)
            except Exception as error:
                if not self._retryable(error) or attempt >= self.max_attempts:
                    terminal = self._terminal(error)
                    if terminal is error:
                        raise
                    raise terminal from error
                time.sleep(self.retry_backoff_seconds * attempt)
                attempt += 1

    def _payload(self, request: GenerationRequest) -> dict[str, object]:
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
            # vLLM rejects continue_final_message together with the default
            # add_generation_prompt=true.
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        else:
            payload["add_generation_prompt"] = True
        return payload

    def _retryable(self, error: BaseException) -> bool:
        """True for server overloads and network blips worth retrying."""
        if isinstance(error, urllib.error.HTTPError):
            return error.code in self.TRANSIENT_HTTP_STATUSES
        if isinstance(error, urllib.error.URLError):
            return isinstance(error.reason, (TimeoutError, ConnectionError))
        return isinstance(error, (TimeoutError, ConnectionError))

    def _terminal(self, error: BaseException) -> BaseException:
        """Wrap a final HTTP failure with the status and response detail."""
        if isinstance(error, urllib.error.HTTPError):
            detail = error.read().decode("utf-8", errors="replace")
            return RuntimeError(
                f"generation request failed with HTTP {error.code}: {detail}"
            )
        return error

    def _post(self, payload: dict[str, object]) -> GenerationResponse:
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(
            http_request, timeout=self.timeout_seconds
        ) as response:
            response_payload = json.loads(response.read().decode("utf-8"))

        try:
            choice = response_payload["choices"][0]
            finish_reason = choice.get("finish_reason")
            return GenerationResponse(
                text=choice["message"]["content"],
                finish_reason=(
                    finish_reason if isinstance(finish_reason, str) else None
                ),
            )
        except (AttributeError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                f"unexpected generation response: {response_payload!r}"
            ) from error


class OpenAIModelCatalog:
    """Read the served model identity and checkpoint root before evaluation."""

    def verify_checkpoint(
        self,
        base_urls: Sequence[str],
        served_model: str,
        checkpoint: str | Path,
        timeout_seconds: float = 30.0,
    ) -> None:
        expected = self._checkpoint_path(checkpoint)
        errors = []
        for base_url in base_urls:
            try:
                models = self.list_models(base_url, timeout_seconds)
            except (OSError, ValueError, RuntimeError) as error:
                raise RuntimeError(
                    "training evaluation cannot verify the served checkpoint "
                    f"at {base_url}/models: {error}"
                ) from error
            matching = [model for model in models if model.get("id") == served_model]
            if not matching:
                raise ValueError(
                    f"served model {served_model!r} is not exposed by {base_url}"
                )
            for model in matching:
                root = model.get("root")
                if root is not None and not isinstance(root, str):
                    errors.append(
                        f"served model {served_model!r} at {base_url} has an "
                        "invalid root; checkpoint provenance cannot be verified"
                    )
                elif root is not None and self._checkpoint_path(root) != expected:
                    errors.append(
                        f"served model {served_model!r} at {base_url} uses {root!r}, "
                        f"not the training checkpoint {expected!r}"
                    )
                elif root is None:
                    errors.append(
                        f"served model {served_model!r} at {base_url} has no root; "
                        "checkpoint provenance cannot be verified"
                    )
        if errors:
            raise ValueError("; ".join(errors))

    @staticmethod
    def _checkpoint_path(value: str | Path) -> str:
        """Resolve local aliases; retain a normalized path for remote mounts."""
        path = Path(value).expanduser()
        if path.exists():
            return str(path.resolve())
        return os.path.normpath(os.path.abspath(path))

    def list_models(self, base_url: str, timeout_seconds: float) -> list[dict]:
        request = urllib.request.Request(f"{base_url.rstrip('/')}/models", method="GET")
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise RuntimeError("model list response has no object rows in data")
        return rows


class RoundRobinGenerator:
    """Distributes requests across equivalent OpenAI-compatible endpoints.

    Each call reserves the next endpoint under a lock, so concurrent callers
    spread evenly. A failed endpoint fails over to the following endpoints in
    rotation; the call raises only when every endpoint fails.
    """

    def __init__(self, generators: Sequence[Generator]) -> None:
        if not generators:
            raise ValueError("RoundRobinGenerator needs at least one endpoint")
        self.generators = tuple(generators)
        self._cursor = 0
        self._lock = threading.Lock()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        with self._lock:
            start = self._cursor
            self._cursor = (start + 1) % len(self.generators)

        last_error: Exception | None = None
        for offset in range(len(self.generators)):
            generator = self.generators[(start + offset) % len(self.generators)]
            try:
                return generator.generate(request)
            except Exception as error:
                last_error = error
        raise RuntimeError("all generation endpoints failed") from last_error
