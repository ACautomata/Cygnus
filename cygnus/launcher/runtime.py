"""Training process and run artifacts shared by launcher families."""

import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


DEVICE_INFO = """import importlib.metadata as md
import torch
print("torch", torch.__version__, "hip", torch.version.hip,
      "cuda_available", torch.cuda.is_available(),
      "device_count", torch.cuda.device_count())
for name in ("triton", "vllm", "vllm-hcu", "transformers", "ray", "numpy",
             "tensordict", "transferqueue", "math-verify", "flash-attn",
             "lightop", "deepgemm", "lmslim", "torchvision"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "ABSENT")
"""


class Runner(Protocol):
    def run(
        self, argv: list[str], env: dict[str, str], log: Path | None = None
    ) -> int: ...


class ProcessRunner:
    def run(self, argv: list[str], env: dict[str, str], log: Path | None = None) -> int:
        if log is None:
            status = subprocess.run(argv, env=env, check=False).returncode
        else:
            with (
                log.open("a", encoding="utf-8") as stream,
                subprocess.Popen(
                    argv,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                ) as process,
            ):
                assert process.stdout is not None
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                status = process.wait()
        return status if status >= 0 else 128 - status


class SequenceError(ValueError):
    """A batch cannot be distributed over eight cards."""


@dataclass
class TrainingRuntime:
    runner: Runner
    dtk_path: str = '/opt/dtk/env.sh'

    def check_sequences(self, train_batch: str, rollout_n: str) -> int:
        count = int(train_batch) * int(rollout_n)
        if count < 8 or count % 8:
            raise SequenceError(
                f"TRAIN_BATCH * ROLLOUT_N = {count}; verl requires a positive multiple of the 8 GPUs"
            )
        return count

    def dtk(self, argv: list[str]) -> list[str]:
        return ["bash", "-c", f'source {shlex.quote(self.dtk_path)} && exec "$@"', "cygnus", *argv]

    def train(self, overrides: list[str], env: dict[str, str], log: Path | None) -> int:
        return self.runner.run(
            self.dtk(
                [
                    "/usr/bin/python3",
                    "-m",
                    "verl.trainer.main_ppo",
                    "--config-path=config",
                    "--config-name=ppo_trainer",
                    *overrides,
                ]
            ),
            env,
            log,
        )

    def stop_ray(self, env: dict[str, str]) -> None:
        self.runner.run(self.dtk(["ray", "stop", "--force"]), env)

    def freeze(self, run: Path, family: str, values: dict[str, str]) -> None:
        launch = run / "launch.sh"
        try:
            stream = launch.open("x", encoding="utf-8")
        except FileExistsError:
            return
        with stream:
            print("#!/usr/bin/env bash", "set -e", sep="\n", file=stream)
            for key, value in values.items():
                print(f"export {key}={shlex.quote(value)}", file=stream)
            print(
                'export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"',
                file=stream,
            )
            print(
                "exec",
                shlex.join([sys.executable, "-m", "cygnus.cli", "train", family]),
                file=stream,
            )
        launch.chmod(0o755)

    def check_path(self, path: str | Path) -> None:
        value = Path(path)
        if (
            not str(path)
            or value == Path("/")
            or value.is_relative_to("/root")
            or value.is_relative_to("/tmp")
            or ".." in value.parts
        ):
            raise ValueError(f"unsafe non-persistent path: {path}")
        if not value.is_absolute():
            raise ValueError(
                f"every model, data, and output path must be absolute: {path}"
            )

    def check_mount(self, path: str | Path) -> None:
        self.check_path(path)
        try:
            target, kind = (
                subprocess.check_output(
                    ["findmnt", "-T", str(path), "-n", "-o", "TARGET,FSTYPE"], text=True
                )
                .strip()
                .rsplit(maxsplit=1)
            )
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            raise ValueError(
                f"cannot identify the filesystem mount for {path}"
            ) from error
        if target == "/" or kind == "overlay":
            raise ValueError(
                f"path is not on a dedicated external mount: {path} ({target}, {kind})"
            )
