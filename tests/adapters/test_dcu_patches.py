import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUBMODULE_PATCHES = (
    ROOT / "patches" / "dcu" / "0001-hcu-init.patch",
    ROOT / "patches" / "dcu" / "0003-vllm-moe-expert-map-guard.patch",
    ROOT / "patches" / "verl" / "0004-linear-lr-scheduler.patch",
    ROOT / "patches" / "verl" / "0005-truncated-rollout-mask.patch",
    ROOT / "patches" / "verl" / "0006-rollout-corr-distribution.patch",
)
ROOT_PATCH = ROOT / "patches" / "dcu" / "0002-hcu-adaptor-optional-megatron.patch"


class AuditedBaseFixture:
    """A real nested Git deployment built from the committed patch contexts."""

    def __init__(self, path: Path) -> None:
        self.root = path / "verl-das"
        self.submodule = self.root / "third_party" / "verl"
        self.submodule.mkdir(parents=True)
        self.git(self.submodule, "init", "-q")
        self.git(self.submodule, "config", "user.email", "test@example.invalid")
        self.git(self.submodule, "config", "user.name", "Patch fixture")
        for patch in SUBMODULE_PATCHES:
            self.write_originals(self.submodule, patch)
        self.git(self.submodule, "add", ".")
        self.git(self.submodule, "commit", "-qm", "pristine verl")
        revision = self.git(self.submodule, "rev-parse", "HEAD").stdout.strip()
        self.git(self.root, "init", "-q")
        self.git(self.root, "config", "user.email", "test@example.invalid")
        self.git(self.root, "config", "user.name", "Patch fixture")
        (self.root / ".gitmodules").write_text(
            '[submodule "third_party/verl"]\n'
            "\tpath = third_party/verl\n"
            "\turl = ../verl\n",
            encoding="utf-8",
        )
        self.write_originals(self.root, ROOT_PATCH)
        self.git(self.root, "add", ".gitmodules", "hcu_verl/adaptor/verl_adaptor.py")
        self.git(self.root, "commit", "-qm", "pristine verl-das")
        self.git(
            self.root, "update-index", "--add", "--cacheinfo",
            f"160000,{revision},third_party/verl",
        )
        self.git(self.root, "commit", "-qm", "pin verl")

    def git(self, repository: Path, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True, text=True, check=True,
        )

    def write_originals(self, repository: Path, patch: Path) -> None:
        contents: dict[str, list[str]] = {}
        filename = None
        for line in patch.read_text(encoding="utf-8").splitlines():
            if line.startswith("--- a/"):
                filename = line.split()[1][2:]
                contents[filename] = []
            elif filename and (line.startswith(" ") or line.startswith("-")):
                contents[filename].append(line[1:])
        for filename, lines in contents.items():
            path = repository / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def apply_audited_patches(self) -> None:
        for patch in SUBMODULE_PATCHES:
            self.git(self.submodule, "apply", str(patch))
        self.git(self.root, "apply", str(ROOT_PATCH))

    def check(self) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / "apply_dcu_patches.sh")],
            env={**os.environ, "VERL_DAS_ROOT": str(self.root), "CHECK_ONLY": "1"},
            capture_output=True, text=True, check=False,
        )

    def digest(self) -> str:
        digest = hashlib.sha256()
        for repository in (self.root, self.submodule):
            status = self.git(repository, "status", "--porcelain=v2", "--untracked-files=all")
            revision = self.git(repository, "rev-parse", "HEAD").stdout
            digest.update(revision.encode())
            digest.update(status.stdout.encode())
            for path in sorted(repository.rglob("*")):
                if path.is_file() and ".git" not in path.parts:
                    digest.update(str(path.relative_to(repository)).encode())
                    digest.update(path.read_bytes())
        return digest.hexdigest()


@pytest.mark.parametrize(
    "state,accepted",
    [
        ("pristine", True),
        ("fully-audited-patched", True),
        ("partially-patched", False),
        ("unreviewed-change-to-patched-file", False),
        ("unreviewed-additional-file-change", False),
    ],
)
def test_read_only_patch_precheck_accepts_only_pristine_or_exactly_patched(
    tmp_path, state, accepted
):
    fixture = AuditedBaseFixture(tmp_path)
    if state != "pristine":
        fixture.apply_audited_patches()
    if state == "partially-patched":
        fixture.git(fixture.submodule, "apply", "-R", str(SUBMODULE_PATCHES[-1]))
    if state == "unreviewed-change-to-patched-file":
        with (fixture.submodule / "verl" / "__init__.py").open("a") as handle:
            handle.write("\n# unreviewed local change\n")
    if state == "unreviewed-additional-file-change":
        (fixture.root / "unreviewed.txt").write_text("not audited\n")
    before = fixture.digest()

    result = fixture.check()

    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    assert fixture.digest() == before


def test_apply_mode_turns_the_same_pristine_base_into_the_audited_state(tmp_path):
    fixture = AuditedBaseFixture(tmp_path)

    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "apply_dcu_patches.sh")],
        env={**os.environ, "VERL_DAS_ROOT": str(fixture.root), "CHECK_ONLY": "0"},
        capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert fixture.check().returncode == 0


def test_read_only_precheck_rejects_staged_unreviewed_changes(tmp_path):
    fixture = AuditedBaseFixture(tmp_path)
    path = fixture.submodule / "verl" / "__init__.py"
    path.write_text(path.read_text() + "\n# staged unreviewed change\n")
    fixture.git(fixture.submodule, "add", "verl/__init__.py")
    before = fixture.digest()

    result = fixture.check()

    assert result.returncode != 0
    assert fixture.digest() == before
