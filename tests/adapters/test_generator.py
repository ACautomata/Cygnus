"""Tests for the multi-endpoint generation adapter."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    OpenAICompatibleGenerator,
    RoundRobinGenerator,
)

REQUEST = GenerationRequest(messages=())


class RecordingEndpoint:
    """Generator double that records requests and optionally fails."""

    def __init__(self, name, fail=False):
        self.name = name
        self.fail = fail
        self.requests = []
        self._lock = threading.Lock()

    def generate(self, request):
        with self._lock:
            self.requests.append(request)
        if self.fail:
            raise RuntimeError(f"{self.name} failed")
        return GenerationResponse(text=self.name)


def test_round_robin_distributes_requests_in_order():
    endpoints = [
        RecordingEndpoint("a"),
        RecordingEndpoint("b"),
        RecordingEndpoint("c"),
    ]
    generator = RoundRobinGenerator(endpoints)

    texts = [generator.generate(REQUEST).text for _ in range(5)]

    assert texts == ["a", "b", "c", "a", "b"]
    assert [len(endpoint.requests) for endpoint in endpoints] == [2, 2, 1]


def test_round_robin_fails_over_to_the_next_endpoint():
    endpoints = [RecordingEndpoint("a", fail=True), RecordingEndpoint("b")]
    generator = RoundRobinGenerator(endpoints)

    assert generator.generate(REQUEST).text == "b"
    assert len(endpoints[0].requests) == 1
    assert len(endpoints[1].requests) == 1


def test_round_robin_raises_when_every_endpoint_fails():
    generator = RoundRobinGenerator(
        [RecordingEndpoint("a", fail=True), RecordingEndpoint("b", fail=True)]
    )

    with pytest.raises(RuntimeError, match="all generation endpoints failed"):
        generator.generate(REQUEST)


def test_round_robin_rejects_an_empty_endpoint_list():
    with pytest.raises(ValueError):
        RoundRobinGenerator([])


def test_round_robin_spreads_concurrent_requests_evenly():
    endpoints = [
        RecordingEndpoint("a"),
        RecordingEndpoint("b"),
        RecordingEndpoint("c"),
    ]
    generator = RoundRobinGenerator(endpoints)

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(lambda _: generator.generate(REQUEST), range(6)))

    assert [len(endpoint.requests) for endpoint in endpoints] == [2, 2, 2]


class ChatCompletionHandler(BaseHTTPRequestHandler):
    """Serves one OpenAI-compatible completion and records the request."""

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(length))
        self.server.payloads.append(payload)
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return


class FakeChatServer:
    """A local OpenAI-compatible endpoint for adapter tests."""

    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ChatCompletionHandler)
        self.server.payloads = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        host, port = self.server.server_address
        return f"http://{host}:{port}/v1"

    @property
    def payloads(self):
        return self.server.payloads

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()


class FlakyChatHandler(BaseHTTPRequestHandler):
    """Serves the scripted status codes first, then a normal completion."""

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        self.rfile.read(length)
        self.server.attempts += 1
        status = self.server.statuses.pop(0) if self.server.statuses else 200
        if status == 200:
            body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode(
                "utf-8"
            )
        else:
            body = json.dumps({"error": "boom"}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return


class FlakyChatServer:
    """A local endpoint that fails with scripted status codes first."""

    def __init__(self, statuses):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FlakyChatHandler)
        self.server.statuses = list(statuses)
        self.server.attempts = 0
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        host, port = self.server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()


def test_openai_generator_retries_a_transient_server_error():
    with FlakyChatServer([503]) as server:
        generator = OpenAICompatibleGenerator(
            server.base_url,
            "model",
            max_attempts=3,
            retry_backoff_seconds=0.01,
        )
        response = generator.generate(REQUEST)

    assert response.text == "ok"
    assert server.server.attempts == 2


def test_openai_generator_stops_retrying_after_the_last_attempt():
    with FlakyChatServer([503, 503]) as server:
        generator = OpenAICompatibleGenerator(
            server.base_url,
            "model",
            max_attempts=2,
            retry_backoff_seconds=0.01,
        )
        with pytest.raises(RuntimeError, match="HTTP 503"):
            generator.generate(REQUEST)

    assert server.server.attempts == 2


def test_openai_generator_does_not_retry_a_client_error():
    with FlakyChatServer([400]) as server:
        generator = OpenAICompatibleGenerator(
            server.base_url,
            "model",
            max_attempts=3,
            retry_backoff_seconds=0.01,
        )
        with pytest.raises(RuntimeError, match="HTTP 400"):
            generator.generate(REQUEST)

    assert server.server.attempts == 1


def test_openai_generator_marks_a_continuation_without_a_generation_prompt():
    with FakeChatServer() as server:
        generator = OpenAICompatibleGenerator(server.base_url, "model")
        response = generator.generate(
            GenerationRequest(
                messages=(ChatMessage(role="assistant", content="partial"),),
                max_tokens=20,
                continue_final_message=True,
            )
        )

    assert response.text == "ok"
    payload = server.payloads[0]
    assert payload["continue_final_message"] is True
    assert payload["add_generation_prompt"] is False


def test_openai_generator_asks_for_a_new_assistant_message_by_default():
    with FakeChatServer() as server:
        generator = OpenAICompatibleGenerator(server.base_url, "model")
        generator.generate(REQUEST)

    assert server.payloads[0]["add_generation_prompt"] is True


class FinishReasonHandler(BaseHTTPRequestHandler):
    """Serves one completion with an explicit finish reason."""

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        self.rfile.read(length)
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": "partial"},
                        "finish_reason": self.server.finish_reason,
                    }
                ]
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return


def test_openai_generator_records_finish_reason_from_the_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FinishReasonHandler)
    server.finish_reason = "length"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        generator = OpenAICompatibleGenerator(f"http://{host}:{port}/v1", "model")
        response = generator.generate(REQUEST)
    finally:
        server.shutdown()
        server.server_close()

    assert response.text == "partial"
    assert response.finish_reason == "length"
