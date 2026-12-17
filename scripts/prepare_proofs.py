#!/usr/bin/env python3
"""Prepare shared Lean dependencies and build the Frontier project once.

Dependency preparation and project compilation are separate:

* Dependency artifacts are fetched and built into a shared, read-only cache
  directory keyed by the exact ``proofs/lean-toolchain`` and
  ``proofs/lake-manifest.json`` contents.  A fresh worktree links
  ``proofs/.lake/packages`` to that cache.
* Frontier build outputs stay in the invoking worktree's own
  ``proofs/.lake/build`` directory.
* Preparation never runs ``lake update`` and fails if the manifest changes.

First-use preparation is serialized within a process and across concurrent
workers with a file lock.  A successful build is recorded in the worktree;
failures are returned with their output and never written as a success cache.

``--clean`` / ``--clean-cache`` are explicit escape hatches for toolchain or
cache debugging.  They are not part of normal ticket, merge, or CI validation.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator, Mapping

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROOFS = ROOT / "proofs"

CACHE_ENV = "CYGNUS_LEAN_CACHE_DIR"
BUILD_MARKER = "cygnus-build-success.json"
READY_MARKER = "ready.json"

_LEAN_INPUT_FILES = (
    "lean-toolchain",
    "lakefile.toml",
    "lake-manifest.json",
    "Frontier.lean",
)


@dataclass
class BuildResult:
    success: bool
    identity: str
    cache_dir: Path
    packages_dir: Path
    build_dir: Path
    reason: str = ""
    output: str = ""
    reused_deps: bool = False
    reused_build: bool = False
    commands: list[list[str]] = field(default_factory=list)

    def require_success(self) -> "BuildResult":
        """Raise an assertion error carrying the build output on failure."""
        if not self.success:
            raise AssertionError(
                "Frontier build preparation failed"
                + (f": {self.reason}" if self.reason else "")
                + (f"\n{self.output}" if self.output else "")
            )
        return self


class ProofCache:
    """Shared dependency cache layout and the filesystem operations it needs."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def default_root(cls) -> Path:
        override = os.environ.get(CACHE_ENV)
        if override:
            return Path(override).expanduser()
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
        return base / "cygnus-lean"

    def entry(self, identity: str) -> Path:
        return self.root / identity

    def lock_path(self, name: str) -> Path:
        return self.root / "locks" / name

    @staticmethod
    def sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def identity(proofs_dir: Path) -> str:
        """Hash the exact toolchain and resolved dependency manifest contents."""
        toolchain = (proofs_dir / "lean-toolchain").read_bytes()
        manifest = (proofs_dir / "lake-manifest.json").read_bytes()
        digest = hashlib.sha256()
        for label, payload in (
            (b"lean-toolchain", toolchain),
            (b"lake-manifest.json", manifest),
        ):
            digest.update(label + b"\0" + str(len(payload)).encode() + b"\0" + payload)
        return digest.hexdigest()

    @staticmethod
    def source_fingerprint(proofs_dir: Path) -> str:
        """Fingerprint the Lean project inputs that affect the Frontier build.

        Documentation and derived artifacts under ``proofs/`` (README, TeX
        writeups, theorem classification) do not change the build output, so
        editing them must not invalidate the build marker.
        """
        candidates: list[Path] = []
        for name in _LEAN_INPUT_FILES:
            path = proofs_dir / name
            if path.is_file():
                candidates.append(path)
        frontier = proofs_dir / "Frontier"
        if frontier.is_dir():
            candidates.extend(
                path for path in frontier.rglob("*.lean") if path.is_file()
            )
        digest = hashlib.sha256()
        for path in sorted(
            candidates,
            key=lambda item: item.relative_to(proofs_dir).as_posix(),
        ):
            relative = path.relative_to(proofs_dir).as_posix()
            digest.update(relative.encode() + b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    @staticmethod
    def manifest_digest(proofs_dir: Path) -> str:
        return ProofCache.sha256_bytes(
            (proofs_dir / "lake-manifest.json").read_bytes()
        )

    @staticmethod
    @contextmanager
    def file_lock(path: Path) -> Iterator[None]:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()

    @staticmethod
    def force_rmtree(path: Path) -> None:
        if not path.exists() and not path.is_symlink():
            return
        if path.is_symlink() or path.is_file():
            path.unlink()
            return
        for root, dirs, files in os.walk(path):
            os.chmod(root, 0o755)
            for name in dirs:
                os.chmod(os.path.join(root, name), 0o755)
            for name in files:
                os.chmod(os.path.join(root, name), 0o644)
        shutil.rmtree(path)

    @staticmethod
    def make_read_only(path: Path) -> None:
        for root, dirs, files in os.walk(path, topdown=False):
            for name in files:
                os.chmod(os.path.join(root, name), 0o444)
            for name in dirs:
                os.chmod(os.path.join(root, name), 0o555)
        os.chmod(path, 0o555)

    @staticmethod
    def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    @staticmethod
    def resolve_lake() -> str:
        return shutil.which("lake") or "lake"

    @staticmethod
    def run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )

    @staticmethod
    def entry_ready(entry: Path) -> bool:
        ready = entry / READY_MARKER
        packages = entry / "packages"
        if not ready.is_file() or not packages.is_dir():
            return False
        try:
            payload = json.loads(ready.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return payload.get("identity") == entry.name

    @staticmethod
    def prepare_dependencies(
        proofs_dir: Path,
        entry: Path,
        identity: str,
        cache_root: Path,
        lake: str,
        commands: list[list[str]],
    ) -> tuple[bool, str, str]:
        """Fetch dependency artifacts into a staging dir and publish them."""
        staging = cache_root / f".staging-{identity}-{os.getpid()}-{uuid.uuid4().hex}"
        staging.mkdir(parents=True, exist_ok=False)
        output_parts: list[str] = []
        try:
            for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"):
                source = proofs_dir / name
                if source.is_file():
                    shutil.copy2(source, staging / name)
            manifest_before = ProofCache.manifest_digest(staging)
            command = [lake, "exe", "cache", "get"]
            commands.append(command)
            completed = ProofCache.run(command, staging)
            output_parts.append(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                return (
                    False,
                    f"dependency preparation failed (exit {completed.returncode})",
                    "".join(output_parts),
                )
            if ProofCache.manifest_digest(staging) != manifest_before:
                return (
                    False,
                    "dependency preparation modified lake-manifest.json",
                    "".join(output_parts),
                )
            # Complete dependency package artifacts (including package build
            # targets such as proofwidgets' widget) while the staging tree is
            # still writable, so published packages need no further writes.
            command = [lake, "build", "Mathlib"]
            commands.append(command)
            completed = ProofCache.run(command, staging)
            output_parts.append(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                return (
                    False,
                    f"dependency build failed (exit {completed.returncode})",
                    "".join(output_parts),
                )
            if ProofCache.manifest_digest(staging) != manifest_before:
                return (
                    False,
                    "dependency build modified lake-manifest.json",
                    "".join(output_parts),
                )
            staged_packages = staging / ".lake" / "packages"
            if not staged_packages.is_dir():
                return (
                    False,
                    "dependency preparation produced no .lake/packages directory",
                    "".join(output_parts),
                )

            if entry.exists():
                ProofCache.force_rmtree(entry)
            entry.mkdir(parents=True, exist_ok=True)
            os.replace(staged_packages, entry / "packages")
            ProofCache.make_read_only(entry / "packages")
            ProofCache.write_json_atomic(
                entry / READY_MARKER,
                {
                    "identity": identity,
                    "toolchain_sha256": ProofCache.sha256_bytes(
                        (proofs_dir / "lean-toolchain").read_bytes()
                    ),
                    "manifest_sha256": ProofCache.sha256_bytes(
                        (proofs_dir / "lake-manifest.json").read_bytes()
                    ),
                },
            )
            return True, "", "".join(output_parts)
        finally:
            ProofCache.force_rmtree(staging)

    @staticmethod
    def link_packages(proofs_dir: Path, packages_dir: Path) -> None:
        lake_dir = proofs_dir / ".lake"
        lake_dir.mkdir(parents=True, exist_ok=True)
        link = lake_dir / "packages"
        if link.is_symlink() and link.resolve() == packages_dir.resolve():
            return
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.exists():
            ProofCache.force_rmtree(link)
        os.symlink(packages_dir, link)

    @staticmethod
    def build_marker_matches(
        proofs_dir: Path, identity: str, fingerprint: str
    ) -> bool:
        marker = proofs_dir / ".lake" / BUILD_MARKER
        if not marker.is_file():
            return False
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            payload.get("identity") == identity
            and payload.get("source_fingerprint") == fingerprint
        )


class ProofPreparer:
    """Prepare dependencies and build Frontier once for a worktree."""

    _results: dict[tuple, BuildResult] = {}
    _results_guard = threading.Lock()
    _key_locks: dict[tuple, threading.Lock] = {}

    def __init__(
        self,
        proofs_dir: Path | str = DEFAULT_PROOFS,
        *,
        cache_dir: Path | str | None = None,
        clean: bool = False,
        clean_cache: bool = False,
    ) -> None:
        self.proofs = Path(proofs_dir).resolve()
        self.cache_root = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir
            else ProofCache.default_root()
        )
        self.clean = clean
        self.clean_cache = clean_cache
        self.identity = ProofCache.identity(self.proofs)
        self.fingerprint = ProofCache.source_fingerprint(self.proofs)
        self.cache = ProofCache(self.cache_root)

    @classmethod
    def _key_lock(cls, key: tuple) -> threading.Lock:
        with cls._results_guard:
            lock = cls._key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                cls._key_locks[key] = lock
            return lock

    def prepare(self) -> BuildResult:
        """Prepare dependencies and build Frontier once for this worktree.

        Safe to call from several threads, processes, or pytest workers:
        first-use preparation is serialized and later calls reuse the
        successful result.
        """
        key = (
            str(self.proofs),
            str(self.cache_root),
            self.identity,
            self.fingerprint,
            self.clean,
            self.clean_cache,
        )
        with self._key_lock(key):
            with self._results_guard:
                cached = self._results.get(key)
            if cached is not None:
                if cached.success:
                    return replace(cached, reused_deps=True, reused_build=True)
                return cached

            result = self._prepare_locked()
            with self._results_guard:
                self._results[key] = result
            return result

    def _prepare_locked(self) -> BuildResult:
        proofs = self.proofs
        identity = self.identity
        fingerprint = self.fingerprint
        entry = self.cache.entry(identity)
        packages_dir = entry / "packages"
        build_dir = proofs / ".lake" / "build"
        lake = ProofCache.resolve_lake()
        commands: list[list[str]] = []
        output_parts: list[str] = []
        manifest_before = ProofCache.manifest_digest(proofs)

        deps_lock = self.cache.lock_path(f"{identity}.lock")
        worktree_key = ProofCache.sha256_bytes(str(proofs).encode())[:16]
        build_lock = self.cache.lock_path(f"build-{worktree_key}-{identity}.lock")

        # 1. Dependency preparation, serialized across workers by cache identity.
        with ProofCache.file_lock(deps_lock):
            if self.clean_cache and entry.exists():
                ProofCache.force_rmtree(entry)
            reused_deps = ProofCache.entry_ready(entry)
            if not reused_deps:
                ok, reason, output = ProofCache.prepare_dependencies(
                    proofs, entry, identity, self.cache_root, lake, commands
                )
                output_parts.append(output)
                if not ok:
                    return self._failure(
                        reason,
                        entry=entry,
                        packages_dir=packages_dir,
                        build_dir=build_dir,
                        output_parts=output_parts,
                        commands=commands,
                    )
            if ProofCache.manifest_digest(proofs) != manifest_before:
                return self._failure(
                    "preparation modified lake-manifest.json",
                    entry=entry,
                    packages_dir=packages_dir,
                    build_dir=build_dir,
                    output_parts=output_parts,
                    commands=commands,
                )

        # 2. Link read-only dependencies into the worktree.
        ProofCache.link_packages(proofs, packages_dir)

        # 3. Project build, serialized per worktree and identity.
        with ProofCache.file_lock(build_lock):
            marker = proofs / ".lake" / BUILD_MARKER
            if self.clean or self.clean_cache:
                ProofCache.force_rmtree(build_dir)
                if marker.exists():
                    marker.unlink()
            reused_build = (
                not self.clean
                and not self.clean_cache
                and ProofCache.build_marker_matches(proofs, identity, fingerprint)
            )
            if not reused_build:
                if marker.exists():
                    marker.unlink()
                command = [lake, "build"]
                commands.append(command)
                completed = ProofCache.run(command, proofs)
                output_parts.append(completed.stdout + completed.stderr)
                if completed.returncode != 0:
                    return self._failure(
                        f"Frontier build failed (exit {completed.returncode})",
                        entry=entry,
                        packages_dir=packages_dir,
                        build_dir=build_dir,
                        output_parts=output_parts,
                        commands=commands,
                        reused_deps=reused_deps,
                    )
                if ProofCache.manifest_digest(proofs) != manifest_before:
                    return self._failure(
                        "Frontier build modified lake-manifest.json",
                        entry=entry,
                        packages_dir=packages_dir,
                        build_dir=build_dir,
                        output_parts=output_parts,
                        commands=commands,
                        reused_deps=reused_deps,
                    )
                ProofCache.write_json_atomic(
                    marker,
                    {
                        "identity": identity,
                        "source_fingerprint": fingerprint,
                    },
                )

        return BuildResult(
            success=True,
            identity=identity,
            cache_dir=entry,
            packages_dir=packages_dir,
            build_dir=build_dir,
            output="".join(output_parts),
            reused_deps=reused_deps,
            reused_build=reused_build,
            commands=commands,
        )

    def _failure(
        self,
        reason: str,
        *,
        entry: Path,
        packages_dir: Path,
        build_dir: Path,
        output_parts: list[str],
        commands: list[list[str]],
        reused_deps: bool = False,
    ) -> BuildResult:
        return BuildResult(
            success=False,
            identity=self.identity,
            cache_dir=entry,
            packages_dir=packages_dir,
            build_dir=build_dir,
            reason=reason,
            output="".join(output_parts),
            reused_deps=reused_deps,
            commands=commands,
        )


class CommandLine:
    """Argument parsing and output for the prepare_proofs script."""

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument(
            "--proofs",
            default=str(DEFAULT_PROOFS),
            help="path to the proofs project (default: repository proofs/)",
        )
        parser.add_argument(
            "--cache-dir",
            default=None,
            help=f"shared dependency cache root (default: ${CACHE_ENV} or ~/.cache/cygnus-lean)",
        )
        parser.add_argument(
            "--clean",
            action="store_true",
            help="remove this worktree's Frontier build outputs and rebuild (cache debugging)",
        )
        parser.add_argument(
            "--clean-cache",
            action="store_true",
            help="remove the shared dependency cache entry for this identity and rebuild",
        )
        parser.add_argument(
            "--json", action="store_true", help="emit machine-readable JSON"
        )
        return parser

    def parse_args(self, argv: list[str] | None) -> argparse.Namespace:
        return self.build_parser().parse_args(argv)

    def run(self, argv: list[str] | None = None) -> int:
        args = self.parse_args(argv)
        result = ProofPreparer(
            args.proofs,
            cache_dir=args.cache_dir,
            clean=args.clean,
            clean_cache=args.clean_cache,
        ).prepare()
        if args.json:
            print(
                json.dumps(
                    {
                        "success": result.success,
                        "identity": result.identity,
                        "cache_dir": str(result.cache_dir),
                        "packages_dir": str(result.packages_dir),
                        "build_dir": str(result.build_dir),
                        "reason": result.reason,
                        "reused_deps": result.reused_deps,
                        "reused_build": result.reused_build,
                        "output": result.output,
                    },
                    indent=2,
                )
            )
        else:
            if result.success:
                state = "reused" if result.reused_build else "built"
                print(f"Frontier {state} (identity {result.identity[:12]})")
            else:
                print(
                    f"Frontier build preparation failed: {result.reason}",
                    file=sys.stderr,
                )
                if result.output:
                    print(result.output, file=sys.stderr)
        return 0 if result.success else 1


def main(argv: list[str] | None = None) -> int:
    return CommandLine().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
