"""Tests for the multi-endpoint generation adapter."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from cygnus.adapters.generator import (
    GenerationRequest,
    GenerationResponse,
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
