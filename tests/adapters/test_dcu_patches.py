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
    ROOT / "patches" / "verl" / "0007-segment-token-mean-loss.patch",
    ROOT / "patches" / "verl" / "0008-dual-segment-tq-rollout.patch",
    ROOT / "patches" / "verl" / "0009-st-expanded-batch-validation.patch",
)
ROOT_PATCH = ROOT / "patches" / "dcu" / "0002-hcu-adaptor-optional-megatron.patch"


class AuditedBaseFixture:
    """A real nested Git deployment built from the committed patch contexts."""

    def __init__(self, path: Path) -> None:
        self.root = path / "verl-das"
        self.submodule = self.root / "third_party" / "verl"
        self.submodule.mkdir(parents=True)
        for repository in (self.submodule, self.root):
            self.git(repository, "init", "-q")
            self.git(repository, "config", "user.email", "test@example.invalid")
            self.git(repository, "config", "user.name", "Patch fixture")
        originals: dict[str, list[str]] = {}
        for patch in SUBMODULE_PATCHES:
            self.collect_originals(patch, originals)
        for filename, blocks in originals.items():
            lines = self.merge_blocks(blocks)
            path = self.submodule / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.git(self.submodule, "add", ".")
        self.git(self.submodule, "commit", "-qm", "pristine verl")
        revision = self.git(self.submodule, "rev-parse", "HEAD").stdout.strip()
        (self.root / ".gitmodules").write_text(
            '[submodule "third_party/verl"]\n'
            "\tpath = third_party/verl\n\turl = ../verl\n",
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

    def collect_originals(
        self, patch: Path, contents: dict[str, list[str]]
    ) -> None:
        """Reconstruct original hunks in source order, never overwrite a file.

        Several audited patches touch one file. The hunk header gives the
        original source order; independent hunks are concatenated, while
        overlapping hunks from separate patches are explicitly rejected.
        """
        filename = None
        start = None
        old_count = None
        hunks: dict[str, list[tuple[int, list[str]]]] = {}
        for line in patch.read_text(encoding="utf-8").splitlines():
            if line.startswith("--- a/"):
                filename = line.split()[1][2:]
                hunks.setdefault(filename, [])
            elif line.startswith("@@ -"):
                start_text = line[4:].split()[0]
                start, count_text = self.parse_hunk_start(start_text)
                old_count = int(count_text)
                hunks[filename].append((start, []))
            elif filename and (line.startswith(" ") or line.startswith("-")):
                hunks[filename][-1][1].append(line[1:])
            elif line.startswith("diff --git "):
                filename = None
        for filename, file_hunks in hunks.items():
            blocks = contents.setdefault(filename, [])
            for start, lines in file_hunks:
                blocks.append((start, lines))

    @staticmethod
    def parse_hunk_start(value: str) -> tuple[int, str]:
        if "," in value:
            start, count = value.split(",", 1)
            return int(start), count
        return int(value), "1"

    def write_originals(self, repository: Path, patch: Path) -> None:
        """Write one patch's original hunks in their original source order."""
        contents: dict[str, list[str]] = {}
        self.collect_originals(patch, contents)
        for filename, blocks in contents.items():
            lines = self.merge_blocks(blocks)
            path = repository / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def merge_blocks(blocks: list[tuple[int, list[str]]]) -> list[str]:
        lines: list[str] = []
        previous_end = 0
        for start, block in sorted(blocks, key=lambda item: item[0]):
            if start < previous_end:
                raise ValueError("overlapping audited original hunks require a full source fixture")
            lines.extend(block)
            previous_end = start + len(block)
        return lines

    def apply_audited_patches(self) -> None:
        for patch in SUBMODULE_PATCHES:
            self.git(self.submodule, "apply", str(patch))
        self.git(self.root, "apply", str(ROOT_PATCH))

    def check(self, apply: bool = False) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / "apply_dcu_patches.sh")],
            env={
                **os.environ, "VERL_DAS_ROOT": str(self.root),
                "CHECK_ONLY": "0" if apply else "1",
            },
            capture_output=True, text=True, check=False,
        )

    def digest(self) -> str:
        digest = hashlib.sha256()
        for repository in (self.root, self.submodule):
            status = self.git(
                repository, "status", "--porcelain=v2", "--untracked-files=all"
            )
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
        ("staged-unreviewed-change", False),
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
    if state in ("unreviewed-change-to-patched-file", "staged-unreviewed-change"):
        with (fixture.submodule / "verl" / "__init__.py").open("a") as handle:
            handle.write("\n# unreviewed local change\n")
        if state == "staged-unreviewed-change":
            fixture.git(fixture.submodule, "add", "verl/__init__.py")
    if state == "unreviewed-additional-file-change":
        (fixture.root / "unreviewed.txt").write_text("not audited\n")
    before = fixture.digest()

    result = fixture.check()

    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    assert fixture.digest() == before


def test_apply_mode_turns_the_same_pristine_base_into_the_audited_state(tmp_path):
    fixture = AuditedBaseFixture(tmp_path)

    result = fixture.check(apply=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert fixture.check().returncode == 0
