"""Offline vLLM replica sessions for evaluation."""

import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from cygnus.launcher.runtime import TrainingRuntime, ProcessRunner


class ReplicaServer:
    def number(self, name: str, value: str, minimum: int = 1) -> int:
        if not value.isascii() or not value.isdecimal() or int(value) < minimum:
            rule = {
                0: "a non-negative integer",
                1: "a positive integer",
            }.get(minimum, f"at least {minimum}")
            raise ValueError(f"{name} must be {rule}, got {value!r}")
        return int(value)

    def start(self, model: str, name: str, logs: Path, first_port: str) -> int:
        count = self.number("REPLICAS", os.getenv("REPLICAS") or "8")
        offset = self.number("CARD_OFFSET", os.getenv("CARD_OFFSET") or "0", 0)
        first = self.number("first-port", first_port)
        length = self.number(
            "MAX_MODEL_LEN", os.getenv("MAX_MODEL_LEN") or "12288", 12288
        )
        cache = os.getenv("HF_HOME")
        if not cache and not Path(model).is_dir():
            raise ValueError(
                f"model {model!r} is not a local directory; set HF_HOME to an existing cache directory before starting offline replicas"
            )
        if cache and not Path(cache).is_dir():
            raise ValueError(f"HF_HOME {cache!r} is not an existing directory")
        logs.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            card, port = offset + index, first + index
            argv = [
                "nohup",
                "vllm",
                "serve",
                model,
                "--served-model-name",
                name,
                "--port",
                str(port),
                "--max-model-len",
                str(length),
                "--gpu-memory-utilization",
                "0.85",
                "--no-enable-prefix-caching",
                "--no-async-scheduling",
            ]
            if Path("/opt/dtk/env.sh").is_file():
                argv = TrainingRuntime(ProcessRunner()).dtk(argv)
            with (logs / f"replica-{index}.log").open("w") as stream:
                child = subprocess.Popen(
                    argv,
                    start_new_session=True,
                    env=dict(
                        os.environ,
                        HIP_VISIBLE_DEVICES=str(card),
                        HF_HUB_OFFLINE="1",
                        HF_HUB_DISABLE_TELEMETRY="1",
                    ),
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            (logs / f"replica-{index}.pid").write_text(f"{child.pid}\n")
            print(f"started replica {index} on card {card} port {port} pid {child.pid}")
        return 0

    def stop(self, logs: Path) -> int:
        for path in logs.glob("replica-*.pid"):
            pid = self.number("pid", path.read_text().strip(), 2)
            try:
                os.killpg(pid, signal.SIGTERM)
                print(f"stopped process group {pid}")
            except ProcessLookupError:
                pass
            path.unlink()
        return 0

    def wait(self, first_port: str, replicas: str, timeout: str) -> int:
        first = self.number("first-port", first_port)
        deadline = time.monotonic() + self.number("timeout", timeout, 0)
        for port in range(first, first + self.number("REPLICAS", replicas)):
            while True:
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/v1/models",
                        timeout=max(0.1, min(5, deadline - time.monotonic())),
                    ):
                        break
                except OSError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        print(
                            f"replica on port {port} not ready before timeout",
                            file=sys.stderr,
                        )
                        return 1
                    time.sleep(min(5, remaining))
            print(f"replica on port {port} ready")
        return 0
