#!/usr/bin/env python3
"""Prepare shared Lean dependencies and build the Frontier project once.

Dependency preparation and project compilation are separate:

* Dependency artifacts are fetched into a shared, read-only cache directory
  keyed by the exact ``proofs/lean-toolchain`` and ``proofs/lake-manifest.json``
  contents.  A fresh worktree links ``proofs/.lake/packages`` to that cache.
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
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from dataclasses import replace
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROOFS = ROOT / "proofs"

CACHE_ENV = "CYGNUS_LEAN_CACHE_DIR"
BUILD_MARKER = "cygnus-build-success.json"
READY_MARKER = "ready.json"

_EXCLUDED_DIRS = {".lake", ".git", "__pycache__"}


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


def default_cache_root() -> Path:
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "cygnus-lean"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cache_identity(proofs_dir: Path) -> str:
    """Hash the exact toolchain and resolved dependency manifest contents."""
    toolchain = (proofs_dir / "lean-toolchain").read_bytes()
    manifest = (proofs_dir / "lake-manifest.json").read_bytes()
    digest = hashlib.sha256()
    for label, payload in ((b"lean-toolchain", toolchain), (b"lake-manifest.json", manifest)):
        digest.update(label + b"\0" + str(len(payload)).encode() + b"\0" + payload)
    return digest.hexdigest()


def source_fingerprint(proofs_dir: Path) -> str:
    """Fingerprint the worktree's project sources (excluding build outputs)."""
    digest = hashlib.sha256()
    for path in sorted(proofs_dir.rglob("*")):
        relative = path.relative_to(proofs_dir)
        if any(part in _EXCLUDED_DIRS for part in relative.parts):
            continue
        if not path.is_file():
            continue
        digest.update(str(relative).encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _manifest_digest(proofs_dir: Path) -> str:
    return _sha256_bytes((proofs_dir / "lake-manifest.json").read_bytes())


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - non-POSIX fallback
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:  # pragma: no cover
            pass
        handle.close()


def _force_rmtree(path: Path) -> None:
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


def _make_read_only(path: Path) -> None:
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            os.chmod(os.path.join(root, name), 0o444)
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o555)
    os.chmod(path, 0o555)


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _resolve_lake() -> str:
    return shutil.which("lake") or "lake"


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _deps_ready(entry: Path) -> bool:
    ready = entry / READY_MARKER
    packages = entry / "packages"
    if not ready.is_file() or not packages.is_dir():
        return False
    try:
        payload = json.loads(ready.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("identity") == entry.name


def _prepare_dependencies(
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
        manifest_before = _manifest_digest(staging)
        command = [lake, "exe", "cache", "get"]
        commands.append(command)
        completed = _run(command, staging)
        output_parts.append(completed.stdout + completed.stderr)
        if completed.returncode != 0:
            return False, f"dependency preparation failed (exit {completed.returncode})", "".join(output_parts)
        if _manifest_digest(staging) != manifest_before:
            return False, "dependency preparation modified lake-manifest.json", "".join(output_parts)
        staged_packages = staging / ".lake" / "packages"
        if not staged_packages.is_dir():
            return False, "dependency preparation produced no .lake/packages directory", "".join(output_parts)

        if entry.exists():
            _force_rmtree(entry)
        entry.mkdir(parents=True, exist_ok=True)
        os.replace(staged_packages, entry / "packages")
        _make_read_only(entry / "packages")
        _write_json_atomic(
            entry / READY_MARKER,
            {
                "identity": identity,
                "toolchain_sha256": _sha256_bytes((proofs_dir / "lean-toolchain").read_bytes()),
                "manifest_sha256": _sha256_bytes((proofs_dir / "lake-manifest.json").read_bytes()),
            },
        )
        return True, "", "".join(output_parts)
    finally:
        _force_rmtree(staging)


def _link_packages(proofs_dir: Path, packages_dir: Path) -> None:
    lake_dir = proofs_dir / ".lake"
    lake_dir.mkdir(parents=True, exist_ok=True)
    link = lake_dir / "packages"
    if link.is_symlink() and link.resolve() == packages_dir.resolve():
        return
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.exists():
        _force_rmtree(link)
    os.symlink(packages_dir, link)


def _build_marker_matches(proofs_dir: Path, identity: str, fingerprint: str) -> bool:
    marker = proofs_dir / ".lake" / BUILD_MARKER
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("identity") == identity and payload.get("source_fingerprint") == fingerprint


_RESULTS: dict[tuple, BuildResult] = {}
_RESULTS_GUARD = threading.Lock()
_KEY_LOCKS: dict[tuple, threading.Lock] = {}


def _key_lock(key: tuple) -> threading.Lock:
    with _RESULTS_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[key] = lock
        return lock


def prepare_proofs(
    proofs_dir: Path | str = DEFAULT_PROOFS,
    *,
    cache_dir: Path | str | None = None,
    clean: bool = False,
    clean_cache: bool = False,
) -> BuildResult:
    """Prepare dependencies and build Frontier once for this worktree.

    Safe to call from several threads, processes, or pytest workers: first-use
    preparation is serialized and later calls reuse the successful result.
    """
    proofs = Path(proofs_dir).resolve()
    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir else default_cache_root()
    identity = cache_identity(proofs)
    fingerprint = source_fingerprint(proofs)
    key = (str(proofs), str(cache_root), identity, fingerprint, clean, clean_cache)

    with _key_lock(key):
        with _RESULTS_GUARD:
            cached = _RESULTS.get(key)
        if cached is not None:
            if cached.success:
                return replace(cached, reused_deps=True, reused_build=True)
            return cached

        result = _prepare_locked(proofs, cache_root, identity, fingerprint, clean, clean_cache)
        with _RESULTS_GUARD:
            _RESULTS[key] = result
        return result


def _prepare_locked(
    proofs: Path,
    cache_root: Path,
    identity: str,
    fingerprint: str,
    clean: bool,
    clean_cache: bool,
) -> BuildResult:
    entry = cache_root / identity
    packages_dir = entry / "packages"
    build_dir = proofs / ".lake" / "build"
    lake = _resolve_lake()
    commands: list[list[str]] = []
    output_parts: list[str] = []
    manifest_before = _manifest_digest(proofs)

    def fail(reason: str, *, reused_deps: bool = False) -> BuildResult:
        return BuildResult(
            success=False,
            identity=identity,
            cache_dir=entry,
            packages_dir=packages_dir,
            build_dir=build_dir,
            reason=reason,
            output="".join(output_parts),
            reused_deps=reused_deps,
            commands=commands,
        )

    locks_dir = cache_root / "locks"
    deps_lock = locks_dir / f"{identity}.lock"
    worktree_key = _sha256_bytes(str(proofs).encode())[:16]
    build_lock = locks_dir / f"build-{worktree_key}-{identity}.lock"

    # 1. Dependency preparation, serialized across workers by cache identity.
    with _file_lock(deps_lock):
        if clean_cache and entry.exists():
            _force_rmtree(entry)
        reused_deps = _deps_ready(entry)
        if not reused_deps:
            ok, reason, output = _prepare_dependencies(
                proofs, entry, identity, cache_root, lake, commands
            )
            output_parts.append(output)
            if not ok:
                return fail(reason)
        if _manifest_digest(proofs) != manifest_before:
            return fail("preparation modified lake-manifest.json")

    # 2. Link read-only dependencies into the worktree.
    _link_packages(proofs, packages_dir)

    # 3. Project build, serialized per worktree and identity.
    with _file_lock(build_lock):
        marker = proofs / ".lake" / BUILD_MARKER
        if clean or clean_cache:
            _force_rmtree(build_dir)
            if marker.exists():
                marker.unlink()
        reused_build = not clean and not clean_cache and _build_marker_matches(
            proofs, identity, fingerprint
        )
        if not reused_build:
            if marker.exists():
                marker.unlink()
            command = [lake, "build"]
            commands.append(command)
            completed = _run(command, proofs)
            output_parts.append(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                return fail(f"Frontier build failed (exit {completed.returncode})", reused_deps=reused_deps)
            if _manifest_digest(proofs) != manifest_before:
                return fail("Frontier build modified lake-manifest.json", reused_deps=reused_deps)
            _write_json_atomic(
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


def parse_args(argv: list[str] | None) -> argparse.Namespace:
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
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = prepare_proofs(
        args.proofs,
        cache_dir=args.cache_dir,
        clean=args.clean,
        clean_cache=args.clean_cache,
    )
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
            print(f"Frontier build preparation failed: {result.reason}", file=sys.stderr)
            if result.output:
                print(result.output, file=sys.stderr)
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
