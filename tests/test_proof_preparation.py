"""Lean dependency preparation and per-session Frontier build boundary.

These tests drive ``proofs/tools/prepare_proofs.py`` and the shared proof build session
through observable behavior: fake ``lake`` executables in temporary
directories count dependency-preparation and project-build invocations, and a
real temporary Git worktree demonstrates cross-worktree dependency reuse.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

ROOT = Path(__file__).resolve().parents[1]
PREPARE = ROOT / "proofs" / "tools" / "prepare_proofs.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proofs.tools import prepare_proofs  # noqa: E402

TOOLCHAIN = "leanprover/lean4:v4.36.0\n"
MANIFEST = json.dumps(
    {
        "version": "1.3.0",
        "packagesDir": ".lake/packages",
        "packages": [
            {
                "url": "https://github.com/leanprover-community/mathlib4",
                "type": "git",
                "rev": "fc4f59e577feb1a4956671bc04ac18aaaf8cd842",
                "name": "mathlib",
                "manifestFile": "lake-manifest.json",
                "inputRev": "v4.36.0",
                "inherited": False,
            }
        ],
        "name": "frontier",
        "lakeDir": ".lake",
    },
    indent=1,
) + "\n"

FAKE_LAKE = """#!/usr/bin/env bash
set -u
log="${FAKE_LAKE_LOG:?FAKE_LAKE_LOG is required}"
printf '%s\\t%s\\n' "$PWD" "$*" >> "$log"
if [ -n "${FAKE_LAKE_SLEEP:-}" ]; then sleep "$FAKE_LAKE_SLEEP"; fi
cmd="${1:-}"
case "$cmd" in
  exe)
    if [ "${FAKE_LAKE_FAIL_PREP:-0}" = "1" ]; then
      echo "fake cache get failed" >&2
      exit 1
    fi
    mkdir -p .lake/packages/mathlib/.lake/build
    echo prepared > .lake/packages/mathlib/.lake/build/fake.olean
    ;;
  build)
    if [ "${2:-}" = "Mathlib" ]; then
      if [ "${FAKE_LAKE_FAIL_DEPS_BUILD:-0}" = "1" ]; then
        echo "fake Mathlib build failed" >&2
        exit 1
      fi
      mkdir -p .lake/packages/mathlib/.lake/build
      echo built > .lake/packages/mathlib/.lake/build/widget.hash
    else
      if [ "${FAKE_LAKE_FAIL_BUILD:-0}" = "1" ]; then
        echo "fake build failed" >&2
        exit 1
      fi
      mkdir -p .lake/build/lib/lean
      echo built > .lake/build/lib/lean/fake.olean
    fi
    ;;
  env)
    probe=""
    for arg in "$@"; do probe="$arg"; done
    grep '^#print axioms ' "$probe" | while read -r _ _ name; do
      printf "'%s' depends on axioms: [propext, Classical.choice, Quot.sound]\\n" "$name"
    done
    ;;
  update)
    echo "lake update must not be called" >&2
    exit 99
    ;;
esac
exit 0
"""


class FakeLake:
    """Install a fake ``lake`` executable and build its environment."""

    def install(self, bin_dir: Path) -> Path:
        bin_dir.mkdir(parents=True, exist_ok=True)
        lake = bin_dir / "lake"
        lake.write_text(FAKE_LAKE, encoding="utf-8")
        lake.chmod(lake.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return lake

    def environment(self, tmp_path: Path, **extra: str) -> dict[str, str]:
        bin_dir = tmp_path / "fakebin"
        self.install(bin_dir)
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["FAKE_LAKE_LOG"] = str(tmp_path / "lake.log")
        env["CYGNUS_LEAN_CACHE_DIR"] = str(tmp_path / "cache")
        env.update(extra)
        return env


class LeanProject:
    """Create a minimal Lean project tree for preparation tests."""

    def create(self, root: Path) -> Path:
        proofs = root / "proofs"
        (proofs / "Frontier").mkdir(parents=True, exist_ok=True)
        (proofs / "lean-toolchain").write_text(TOOLCHAIN, encoding="utf-8")
        (proofs / "lake-manifest.json").write_text(MANIFEST, encoding="utf-8")
        (proofs / "lakefile.toml").write_text(
            'name = "frontier"\nversion = "0.1.0"\n\n[[lean_lib]]\nname = "Frontier"\n',
            encoding="utf-8",
        )
        (proofs / "Frontier.lean").write_text("import Frontier.Basic\n", encoding="utf-8")
        (proofs / "Frontier" / "Basic.lean").write_text(
            "theorem basic : True := trivial\n", encoding="utf-8"
        )
        return proofs


class LakeLog:
    """Read the fake lake invocation log."""

    def calls(self, tmp_path: Path) -> list[tuple[str, str]]:
        log = tmp_path / "lake.log"
        if not log.exists():
            return []
        calls: list[tuple[str, str]] = []
        for line in log.read_text(encoding="utf-8").splitlines():
            cwd, _, args = line.partition("\t")
            calls.append((cwd, args))
        return calls

    def matching(self, tmp_path: Path, prefix: str) -> list[tuple[str, str]]:
        return [call for call in self.calls(tmp_path) if call[1].startswith(prefix)]

    def exact(self, tmp_path: Path, args: str) -> list[tuple[str, str]]:
        return [call for call in self.calls(tmp_path) if call[1] == args]


class PrepareScript:
    """Run ``proofs/tools/prepare_proofs.py`` as a subprocess."""

    def run(
        self,
        proofs: Path, env: dict[str, str], *args: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(PREPARE), "--proofs", str(proofs), *args],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )


class EnvironmentPatch:
    """Apply environment variables for the duration of a ``with`` block."""

    def __init__(self, env: dict[str, str]) -> None:
        self.env = env

    @contextmanager
    def applied(self) -> Iterator[None]:
        monkeypatch = pytest.MonkeyPatch()
        for key, value in self.env.items():
            monkeypatch.setenv(key, value)
        try:
            yield
        finally:
            monkeypatch.undo()

# FakeLake models the Frontier build and axiom audits. The reward gate
# requires real Lean verdicts from Microscopium and runs in the proof job.
# The repository no longer ships Lean pytest audits, so the proof build session
# is exercised by fixture audit modules written into the temporary repository.
PROOF_AUDIT_MODULES = (
    "test_frontier_estimator_comparison.py",
    "test_frontier_information_state.py",
    "test_frontier_joint_policy.py",
    "test_frontier_paper_accuracy.py",
    "test_frontier_policy_optimization.py",
    "test_frontier_prompt_comparison.py",
    "test_frontier_reward_comparison.py",
    "test_frontier_segment_training.py",
)

PROOF_AUDIT_FIXTURE = '''"""Fixture Lean audit for the shared proof build session."""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import pytest

from tests.conftest import FRONTIER_BUILD_SESSION

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "proofs"
FORBIDDEN = re.compile(r"\\b(sorry|admit|native_decide|axiom)\\b")

pytestmark = pytest.mark.proof


class TestProofAuditFixture(unittest.TestCase):
    def test_frontier_sources_avoid_unsound_shortcuts(self) -> None:
        frontier_build = FRONTIER_BUILD_SESSION.get()
        sources = sorted([*(PROOFS / "Frontier").rglob("*.lean"), PROOFS / "Frontier.lean"])
        assert sources
        for source in sources:
            assert FORBIDDEN.findall(source.read_text(encoding="utf-8")) == [], source
        frontier_build.require_success()

    def test_public_theorems_have_only_standard_axioms(self) -> None:
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        frontier_build = FRONTIER_BUILD_SESSION.get()
        frontier_build.require_success()
        probe = tmp_path / "axioms.lean"
        probe.write_text("#print axioms imported_theorem\\n", encoding="utf-8")
        checked = subprocess.run(
            ["lake", "env", "lean", str(probe)],
            cwd=PROOFS,
            capture_output=True,
            text=True,
            check=False,
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
        assert "sorryAx" not in checked.stdout
        assert "depends on axioms" in checked.stdout
'''


class ProofRepo:
    """A temporary repository carrying the proof build session and preparation code."""

    def copy(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        (repo / "tests" / "audit").mkdir(parents=True)
        shutil.copy(ROOT / "pyproject.toml", repo / "pyproject.toml")
        for name in ("conftest.py", "test_validate.py"):
            shutil.copy(ROOT / "tests" / name, repo / "tests" / name)
        (repo / "tests" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "tests" / "audit" / "__init__.py").write_text("", encoding="utf-8")
        for name in PROOF_AUDIT_MODULES:
            (repo / "tests" / "audit" / name).write_text(
                PROOF_AUDIT_FIXTURE, encoding="utf-8"
            )
        shutil.copytree(
            ROOT / "proofs",
            repo / "proofs",
            ignore=shutil.ignore_patterns(".lake", "*.pdf"),
        )
        return repo


class PytestRunner:
    """Run pytest inside a temporary repository."""

    def run(
        self,
        repo: Path, env: dict[str, str], *args: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )


class GitCommand:
    """Run a git command in a temporary repository."""

    def run(self, root: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
        )

class TestProofPreparation(unittest.TestCase):
    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def test_cache_identity_tracks_exact_toolchain_and_manifest(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = tmp_path / "proofs"
        proofs.mkdir()
        (proofs / "lean-toolchain").write_text(TOOLCHAIN, encoding="utf-8")
        (proofs / "lake-manifest.json").write_text(MANIFEST, encoding="utf-8")

        baseline = prepare_proofs.ProofCache.identity(proofs)
        assert baseline == prepare_proofs.ProofCache.identity(proofs)

        (proofs / "lean-toolchain").write_text("leanprover/lean4:v4.37.0\n", encoding="utf-8")
        changed_toolchain = prepare_proofs.ProofCache.identity(proofs)
        assert changed_toolchain != baseline

        (proofs / "lean-toolchain").write_text(TOOLCHAIN, encoding="utf-8")
        (proofs / "lake-manifest.json").write_text(
            MANIFEST.replace("fc4f59e577feb1a4956671bc04ac18aaaf8cd842", "0" * 40),
            encoding="utf-8",
        )
        changed_manifest = prepare_proofs.ProofCache.identity(proofs)
        assert changed_manifest != baseline
        assert changed_manifest != changed_toolchain

    def test_source_fingerprint_tracks_lean_inputs(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        (proofs / "theorem-classification.json").write_text(
            "{}\n", encoding="utf-8"
        )

        baseline = prepare_proofs.ProofCache.source_fingerprint(proofs)
        assert baseline == prepare_proofs.ProofCache.source_fingerprint(proofs)

        (proofs / "theorem-classification.json").write_text(
            '{"version": 1}\n', encoding="utf-8"
        )
        assert prepare_proofs.ProofCache.source_fingerprint(proofs) == baseline

        (proofs / "Frontier" / "Basic.lean").write_text(
            "theorem basic : True := by trivial\n", encoding="utf-8"
        )
        after_lean = prepare_proofs.ProofCache.source_fingerprint(proofs)
        assert after_lean != baseline

        (proofs / "Frontier.lean").write_text(
            "import Frontier.Basic\n-- changed\n", encoding="utf-8"
        )
        assert prepare_proofs.ProofCache.source_fingerprint(proofs) != after_lean

    def test_frontier_rebuilds_only_after_input_changes(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path)

        first = PrepareScript().run(proofs, env)
        assert first.returncode == 0, first.stdout + first.stderr
        assert len(LakeLog().exact(tmp_path, "build")) == 1

        second = PrepareScript().run(proofs, env)
        assert second.returncode == 0, second.stdout + second.stderr
        assert len(LakeLog().exact(tmp_path, "build")) == 1

        (proofs / "Frontier" / "Basic.lean").write_text(
            "theorem basic : True := by trivial\n", encoding="utf-8"
        )
        third = PrepareScript().run(proofs, env)
        assert third.returncode == 0, third.stdout + third.stderr
        assert len(LakeLog().exact(tmp_path, "build")) == 2

    def test_cold_preparation_prepares_dependencies_into_shared_read_only_cache(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path)
        with EnvironmentPatch(env).applied():
            result = prepare_proofs.ProofPreparer(proofs).prepare()

        assert result.success, result.reason + result.output
        identity = result.identity
        cache_entry = tmp_path / "cache" / identity
        assert result.cache_dir == cache_entry
        assert (cache_entry / "ready.json").is_file()
        packages = cache_entry / "packages"
        assert (packages / "mathlib" / ".lake" / "build" / "fake.olean").is_file()

        # Dependencies are prepared and built in a staging directory, never the
        # worktree, before the packages tree is published read-only.
        prep_calls = LakeLog().matching(tmp_path, "exe cache get")
        assert len(prep_calls) == 1
        assert str(proofs) not in prep_calls[0][0]
        assert str(tmp_path / "cache") in prep_calls[0][0]
        deps_build_calls = LakeLog().matching(tmp_path, "build Mathlib")
        assert len(deps_build_calls) == 1
        assert deps_build_calls[0][0] == prep_calls[0][0]
        assert str(proofs) not in deps_build_calls[0][0]
        assert str(tmp_path / "cache") in deps_build_calls[0][0]
        assert (packages / "mathlib" / ".lake" / "build" / "widget.hash").is_file()

        # Frontier is built exactly once, inside the invoking worktree.
        build_calls = LakeLog().exact(tmp_path, "build")
        assert len(build_calls) == 1
        assert Path(build_calls[0][0]) == proofs
        assert LakeLog().matching(tmp_path, "update") == []

        link = proofs / ".lake" / "packages"
        assert link.is_symlink()
        assert link.resolve() == packages.resolve()
        build_dir = proofs / ".lake" / "build"
        assert build_dir.is_dir() and not build_dir.is_symlink()
        assert (build_dir / "lib" / "lean" / "fake.olean").is_file()
        assert not str(build_dir.resolve()).startswith(str((tmp_path / "cache").resolve()))

        # Published dependency artifacts are read-only to ticket builds.
        for path in [packages, *packages.rglob("*")]:
            mode = path.stat().st_mode
            assert not mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH), path

        # Preparation never mutates the manifest.
        assert (proofs / "lake-manifest.json").read_text(encoding="utf-8") == MANIFEST

    def test_second_preparation_reuses_successful_result(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path)
        with EnvironmentPatch(env).applied():
            first = prepare_proofs.ProofPreparer(proofs).prepare()
            second = prepare_proofs.ProofPreparer(proofs).prepare()

        assert first.success and second.success
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 1
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1
        assert len(LakeLog().exact(tmp_path, "build")) == 1
        assert second.reused_build is True

    def test_failed_build_is_visible_and_never_cached_as_success(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path, FAKE_LAKE_FAIL_BUILD="1")
        with EnvironmentPatch(env).applied():
            first = prepare_proofs.ProofPreparer(proofs).prepare()
            second = prepare_proofs.ProofPreparer(proofs).prepare()

        assert first.success is False
        assert "fake build failed" in (first.reason + first.output)
        assert second.success is False
        # Within one process the failed attempt is not retried.
        assert len(LakeLog().exact(tmp_path, "build")) == 1
        marker = proofs / ".lake" / "cygnus-build-success.json"
        assert not marker.exists()

        # A new process retries instead of trusting a success cache, and still fails.
        cli = PrepareScript().run(proofs, env)
        assert cli.returncode == 1
        assert "fake build failed" in cli.stdout + cli.stderr
        assert len(LakeLog().exact(tmp_path, "build")) == 2
        assert not marker.exists()

    def test_failed_dependency_build_is_reported_and_not_cached(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path, FAKE_LAKE_FAIL_DEPS_BUILD="1")
        with EnvironmentPatch(env).applied():
            first = prepare_proofs.ProofPreparer(proofs).prepare()
            second = prepare_proofs.ProofPreparer(proofs).prepare()

        assert first.success is False
        assert "dependency build failed" in first.reason
        assert "fake Mathlib build failed" in first.output
        assert second.success is False
        # Within one process the failed attempt is not retried.
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1
        # The failed dependency preparation is never published or cached.
        entry = tmp_path / "cache" / first.identity
        assert not (entry / "ready.json").exists()
        assert not (entry / "packages").exists()
        # Frontier is not built when dependency preparation fails.
        assert LakeLog().exact(tmp_path, "build") == []

        # A new process retries instead of trusting a success cache, and still fails.
        cli = PrepareScript().run(proofs, env)
        assert cli.returncode == 1
        assert "dependency build failed" in cli.stdout + cli.stderr
        assert "fake Mathlib build failed" in cli.stdout + cli.stderr
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 2
        assert not (entry / "ready.json").exists()
        assert not (entry / "packages").exists()
        assert LakeLog().exact(tmp_path, "build") == []

    def test_clean_build_escape_hatch_rebuilds_project_and_cache(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path)
        assert PrepareScript().run(proofs, env).returncode == 0
        assert len(LakeLog().exact(tmp_path, "build")) == 1
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 1

        clean = PrepareScript().run(proofs, env, "--clean")
        assert clean.returncode == 0, clean.stdout + clean.stderr
        assert len(LakeLog().exact(tmp_path, "build")) == 2
        # Clean project build still reuses prepared dependencies.
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 1
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1

        clean_cache = PrepareScript().run(proofs, env, "--clean-cache")
        assert clean_cache.returncode == 0, clean_cache.stdout + clean_cache.stderr
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 2
        assert len(LakeLog().exact(tmp_path, "build")) == 3
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 2

    def test_changed_toolchain_or_manifest_uses_a_new_dependency_identity(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path)
        assert PrepareScript().run(proofs, env).returncode == 0
        identity_a = json.loads(PrepareScript().run(proofs, env, "--json").stdout)["identity"]

        (proofs / "lean-toolchain").write_text("leanprover/lean4:v4.37.0\n", encoding="utf-8")
        assert PrepareScript().run(proofs, env).returncode == 0
        identity_b = json.loads(PrepareScript().run(proofs, env, "--json").stdout)["identity"]
        assert identity_b != identity_a
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 2

        (proofs / "lake-manifest.json").write_text(
            MANIFEST.replace("fc4f59e577feb1a4956671bc04ac18aaaf8cd842", "1" * 40),
            encoding="utf-8",
        )
        assert PrepareScript().run(proofs, env).returncode == 0
        identity_c = json.loads(PrepareScript().run(proofs, env, "--json").stdout)["identity"]
        assert identity_c not in {identity_a, identity_b}
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 3
        assert (tmp_path / "cache" / identity_a / "ready.json").is_file()
        assert (tmp_path / "cache" / identity_b / "ready.json").is_file()

    def test_in_process_concurrent_calls_share_one_build(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path, FAKE_LAKE_SLEEP="0.3")
        results = []
        with EnvironmentPatch(env).applied():
            threads = [
                threading.Thread(
                    target=lambda: results.append(
                        prepare_proofs.ProofPreparer(proofs).prepare()
                    )
                )
                for _ in range(3)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        assert len(results) == 3
        assert all(result.success for result in results)
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 1
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1
        assert len(LakeLog().exact(tmp_path, "build")) == 1

    def test_concurrent_workers_serialize_first_preparation(self) -> None:
        tmp_path = self._make_tmp_path()
        proofs = LeanProject().create(tmp_path)
        env = FakeLake().environment(tmp_path, FAKE_LAKE_SLEEP="0.5")
        processes = [
            subprocess.Popen(
                [sys.executable, str(PREPARE), "--proofs", str(proofs)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            for _ in range(2)
        ]
        outputs = [process.communicate() for process in processes]

        assert all(process.returncode == 0 for process in processes), outputs
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 1
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1
        assert len(LakeLog().exact(tmp_path, "build")) == 1

    def test_fresh_git_worktree_reuses_prepared_dependencies(self) -> None:
        tmp_path = self._make_tmp_path()
        main = tmp_path / "main"
        proofs = LeanProject().create(main)
        (main / "proofs" / "tools").mkdir()
        shutil.copy(PREPARE, main / "proofs" / "tools" / "prepare_proofs.py")
        GitCommand().run(main, "init", "-q")
        GitCommand().run(main, "config", "user.email", "test@example.com")
        GitCommand().run(main, "config", "user.name", "Test")
        GitCommand().run(main, "add", "-A")
        GitCommand().run(main, "commit", "-q", "-m", "base")

        worktree = tmp_path / "fresh-worktree"
        GitCommand().run(main, "worktree", "add", "-q", str(worktree), "-b", "ticket/fresh")
        env = FakeLake().environment(tmp_path)

        first = PrepareScript().run(proofs, env)
        assert first.returncode == 0, first.stdout + first.stderr
        assert len(LakeLog().matching(tmp_path, "exe cache get")) == 1
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1
        assert len(LakeLog().exact(tmp_path, "build")) == 1

        (tmp_path / "lake.log").write_text("", encoding="utf-8")
        second = PrepareScript().run(worktree / "proofs", env)

        assert second.returncode == 0, second.stdout + second.stderr
        assert LakeLog().matching(tmp_path, "exe cache get") == []
        assert LakeLog().matching(tmp_path, "build Mathlib") == []
        assert LakeLog().matching(tmp_path, "update") == []
        builds = LakeLog().exact(tmp_path, "build")
        assert len(builds) == 1
        assert Path(builds[0][0]).resolve() == (worktree / "proofs").resolve()

        link = worktree / "proofs" / ".lake" / "packages"
        assert link.is_symlink()
        assert str((tmp_path / "cache").resolve()) in str(link.resolve())
        assert not link.resolve().stat().st_mode & stat.S_IWUSR

        build_dir = worktree / "proofs" / ".lake" / "build"
        assert build_dir.is_dir() and not build_dir.is_symlink()
        assert str(worktree.resolve()) in str(build_dir.resolve())
        assert (build_dir / "lib" / "lean" / "fake.olean").is_file()

    def test_full_proof_session_runs_one_frontier_build(self) -> None:
        tmp_path = self._make_tmp_path()
        repo = ProofRepo().copy(tmp_path)
        env = FakeLake().environment(tmp_path)

        result = PytestRunner().run(repo, env, "-m", "proof")

        assert result.returncode == 0, result.stdout + result.stderr
        assert "16 passed" in result.stdout, result.stdout
        assert len(LakeLog().matching(tmp_path, "build Mathlib")) == 1
        assert len(LakeLog().exact(tmp_path, "build")) == 1
        assert LakeLog().matching(tmp_path, "update") == []
        assert len(LakeLog().matching(tmp_path, "env lean")) == 8
        assert (repo / "proofs" / ".lake" / "cygnus-build-success.json").is_file()

    def test_failed_build_fails_proof_audits(self) -> None:
        tmp_path = self._make_tmp_path()
        repo = ProofRepo().copy(tmp_path)
        env = FakeLake().environment(tmp_path, FAKE_LAKE_FAIL_BUILD="1")

        result = PytestRunner().run(repo, env, "-m", "proof")

        assert result.returncode != 0
        assert "10 passed" not in result.stdout
        assert "fake build failed" in result.stdout + result.stderr
        assert not (repo / "proofs" / ".lake" / "cygnus-build-success.json").exists()

    def test_forbidden_shortcut_still_fails_proof_audit(self) -> None:
        tmp_path = self._make_tmp_path()
        repo = ProofRepo().copy(tmp_path)
        env = FakeLake().environment(tmp_path)
        module = sorted((repo / "proofs" / "Frontier").rglob("*.lean"))[0]
        module.write_text(
            module.read_text(encoding="utf-8") + "\ntheorem shortcut : True := by sorry\n",
            encoding="utf-8",
        )

        result = PytestRunner().run(repo, env, "tests/audit/test_frontier_joint_policy.py")

        assert result.returncode != 0
        assert "sorry" in result.stdout + result.stderr

    def test_prepare_script_does_not_reference_personal_worktrees(self) -> None:
        source = PREPARE.read_text(encoding="utf-8")
        for forbidden in ("/Users/", "spec-154", "openbayes", "http://", "https://"):
            assert forbidden not in source
