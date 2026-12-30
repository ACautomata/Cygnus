import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, NotRequired, TypedDict
from zipfile import ZipFile

import microscopium
import pytest

from cygnus.cli.proof_review import ProofReview
from tests.test_validate import FacadeHarness

ROOT = Path(__file__).resolve().parents[1]


class PullEvent(TypedDict):
    user: dict[str, str | int]
    body: str
    reviews: list[dict[str, Any]]
    base: dict[str, Any]
    head: NotRequired[dict[str, Any]]
    number: NotRequired[int]
    ci_review: NotRequired[dict[str, Any]]


class PullRequest:
    def __init__(self, root):
        self.root = root
        self.data = PullEvent(
            user={"login": "Alice", "id": 11}, body="", reviews=[], base=self.revision(),
        )

    def approval(self, association="COLLABORATOR"):
        return {"user": {"login": "Bob", "id": 22, "type": "User"}, "state": "APPROVED",
                "author_association": association, "commit_id": self.data["head"]["sha"]}

    def revision(self):
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True)
        return {"sha": sha.strip()}

    def commit(self):
        FacadeHarness().git(self.root, "add", ".")
        FacadeHarness().git(self.root, "commit", "-qm", "change")
        self.data["head"] = self.revision()

    def commit_tree(self, message, *parents):
        return subprocess.check_output(
            ["git", "commit-tree", "HEAD^{tree}", "-m", message,
             *(arg for sha in parents for arg in ("-p", sha))], cwd=self.root, text=True,
        ).strip()

    def report(self, status=1):
        path = self.root.parent / "pr.json"
        path.write_text(json.dumps(self.data))
        result = subprocess.run(
            [sys.executable, str(ROOT / "cygnus/cli/proof_review.py"), "--pr", str(path)],
            cwd=self.root, capture_output=True, text=True,
        )
        assert result.returncode == status, (result.stdout, result.stderr)
        self.log = result.stdout
        self.markdown = (self.root / "reports/proof-review.md").read_text()
        return json.loads((self.root / "reports/proof-review.json").read_text())


class TestProofReview(unittest.TestCase):
    def _reward_repo(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        return FacadeHarness().make_reward_repo(tmp_path)

    def _locked_repo(self, reward_repo, monkeypatch):
        # Package the actual collector dependency alongside an import only the base needs.
        monkeypatch.setenv("UV_OFFLINE", "1")
        monkeypatch.setenv("UV_CACHE_DIR", str(reward_repo.parent / "cache"))
        monkeypatch.delenv("UV_LOCKED", raising=False)
        wheel = reward_repo / "legacy-1-py3-none-any.whl"
        package = Path(microscopium.__file__).parent
        with ZipFile(wheel, "w") as archive:
            for source in package.rglob("*.py"):
                archive.write(source, source.relative_to(package.parent))
            archive.writestr("legacy.py", "import os\nassert 'VIRTUAL_ENV' not in os.environ\n")
            archive.writestr("legacy-1.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
            archive.writestr("legacy-1.dist-info/METADATA", "Metadata-Version: 2.1\nName: legacy\nVersion: 1\n")
            archive.writestr("legacy-1.dist-info/RECORD", "")
        (reward_repo / "pyproject.toml").write_text(
            '[project]\nname = "fixture"\nversion = "1"\nrequires-python = ">=3.11"\n'
            f'dependencies = ["legacy"]\n[tool.uv.sources]\nlegacy = {{path = "{wheel.name}"}}\n'
        )
        subprocess.run(["uv", "lock"], cwd=reward_repo, check=True)
        PullRequest(reward_repo).commit()
        return reward_repo

    def test_missing_base_blocks_review(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        pr.data["head"] = pr.revision()
        pr.data["base"]["sha"] = "f" * 40
        assert "base" in pr.report()["errors"][0]

    def test_review_needs_one_merge_base(self):
        for history in ["unrelated", "criss-cross"]:
            with self.subTest(history=history):
                reward_repo = self._reward_repo()
                pr = PullRequest(reward_repo)
                base = pr.data["base"]["sha"]
                if history == "unrelated":
                    head = pr.commit_tree("other root")
                else:
                    left, right = pr.commit_tree("left", base), pr.commit_tree("right", base)
                    pr.data["base"]["sha"] = pr.commit_tree("merge left", left, right)
                    head = pr.commit_tree("merge right", right, left)
                FacadeHarness().git(reward_repo, "checkout", "--detach", head)
                pr.data["head"] = pr.revision()
                report = pr.report()
                assert "unique merge base" in report["errors"][0]
                assert report["changes"] == [] and report["approval"]["decision"] == "unavailable"

    def test_manifest_compares_commits_and_requires_explanations(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        source = reward_repo / "cygnus/reward/formula.py"
        source.write_text(source.read_text().replace("simplify_of_valid", "other")
                          .replace("0.5 * float", "0.25 * float")
                          .replace("outcome in", "outcome maybe in")
                          .replace('"q": "confidence"', '"q": "other"'))
        pr.commit()
        source.write_text("")  # uncommitted edits cannot hide changes
        report = pr.report()
        changes = {row["id"]: row["kinds"] for row in report["changes"]}
        assert {"theorem", "mapping", "conditions"} <= set(changes["reward.brier_term"])
        assert "syntax" in changes["reward.compose"]
        assert "reward.compose" in report["unexplained"]

    def test_only_current_independent_approval_counts(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        source = reward_repo / "cygnus/reward/formula.py"
        source.write_text(source.read_text().replace("float(outcome)", "(1 * float(outcome))"))
        pr.commit()
        pr.data["body"] = ("Proof-review: reward.compose, reward.brier_term | "
                           "multiply by one preserves value | https://example.org/grid")
        assert "approval" in pr.report()["errors"][0]
        approval = pr.approval("OWNER")
        approval["user"]["login"] = "alice"
        approval["html_url"] = "https://github.com/ACautomata/Cygnus/pull/256#pullrequestreview-42"
        pr.data["reviews"] = [approval]
        assert not pr.report()["passed"]
        approval["user"]["login"] = "Bob"
        report = pr.report(0)
        assert report["approved_by"] == ["Bob"]
        assert report["approval"]["source"] == "github_review"
        assert report["approval"]["decision"] == "approved"
        assert report["approval"]["url"] == approval["html_url"]
        for output in (pr.log, pr.markdown):
            assert "github_review" in output and "approved" in output and approval["html_url"] in output
        pr.data["reviews"].append(approval | {"state": "DISMISSED"})
        assert not pr.report()["approved_by"]
        pr.data["reviews"].pop()
        (reward_repo / "README.md").write_text("update")
        pr.commit()
        assert not pr.report()["approved_by"]

    def test_outside_or_unknown_reviewers_cannot_approve_proof_changes(self):
        for association in ["NONE", "CONTRIBUTOR", None]:
            with self.subTest(association=association):
                reward_repo = self._reward_repo()
                pr = PullRequest(reward_repo)
                (reward_repo / "cygnus/cli/proof_review.py").write_text("# change\n")
                pr.commit()
                pr.data["body"] = "Proof-review: gate.proof_review | equivalent | https://example.org/check"
                approval = pr.approval(association)
                if association is None:
                    del approval["author_association"]
                pr.data["reviews"] = [approval]
                report = pr.report()
                assert report["approved_by"] == []
                assert report["errors"] == ["missing independent approval for current head"]

    def test_renamed_accounts_cannot_approve_their_own_pr_or_keep_dismissed_approval(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        (reward_repo / "cygnus/cli/proof_review.py").write_text("# change\n")
        pr.commit()
        pr.data["body"] = "Proof-review: gate.proof_review | equivalent | https://example.org/check"
        author = pr.approval("OWNER")
        author["user"].update(login="former-alice", id=11)
        pr.data["reviews"] = [author]
        assert pr.report()["approved_by"] == []
        dismissal = pr.approval()
        dismissal["user"]["login"] = "renamed-bob"
        dismissal["state"] = "DISMISSED"
        pr.data["reviews"] = [pr.approval(), dismissal]
        assert pr.report()["approved_by"] == []

    def test_reclassification_removal_and_withdrawn_tests_are_visible(self):
        reward_repo = self._reward_repo()
        policy = reward_repo / "cygnus/cli/proof_policy.json"
        name = "cygnus.reward.formula.RewardFormula.compose"
        data = {"python": [{"targets": [name], "owner": "#239", "reason": "bound"}], "lean": []}
        policy.write_text(json.dumps(data))
        pr = PullRequest(reward_repo)
        pr.commit()
        pr.data["base"] = pr.revision()
        data["python"][0].update(owner=None, reason="exempt")
        policy.write_text(json.dumps(data))
        source = reward_repo / "cygnus/reward/formula.py"
        source.write_text(source.read_text().split("    @check(")[0] + "    pass\n")
        pr.commit()
        changes = {row["id"]: row for row in pr.report()["changes"]}
        assert changes["reward.compose"]["kinds"] == ["removed"]
        assert changes["reward.compose"]["before"]["tests"]
        assert changes["policy.python." + name]["after"]["owner"] is None

    def test_current_change_request_overrides_another_approval_until_resolved(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        (reward_repo / "cygnus/cli/proof_review.py").write_text("# change\n")
        pr.commit()
        pr.data["body"] = "Proof-review: gate.proof_review | equivalent | https://example.org/check"
        approval = pr.approval("MEMBER")
        for user in ({"login": "Bob"}, {"login": "app[bot]", "type": "Bot"}):
            pr.data["reviews"] = [approval | {"user": user}]
            assert not pr.report()["approved_by"]
        other = approval | {"user": {"login": "Carol", "id": 33, "type": "User"}}
        pr.data["reviews"] = [approval, other | {"state": "CHANGES_REQUESTED"},
                              other | {"state": "COMMENTED"}]
        assert pr.report()["approval"]["decision"] == "changes_requested"
        pr.data["reviews"].append(other)
        assert pr.report(0)["approved_by"] == ["Bob", "Carol"]

    def test_withdrawn_test_and_added_relation(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        source = reward_repo / "cygnus/reward/formula.py"
        source.write_text(source.read_text().replace('id="reward.compose"', 'id="reward.new"')
                          .replace("tests=_IDENTITY_TESTS", "tests=()"))
        pr.commit()
        changes = {row["id"]: row["kinds"] for row in pr.report()["changes"]}
        assert changes["reward.new"] == ["added"]
        assert "tests" in changes["reward.brier_term"]

    def test_removing_evidence_file_requires_review_even_with_declarations_unchanged(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        (reward_repo / "tests/reward/test_reward_identity.py").unlink()
        pr.commit()
        changes = pr.report()["changes"]
        assert {row["id"] for row in changes} == {"reward.compose", "reward.brier_term"}
        assert all("test_source" in row["kinds"] for row in changes)

    def test_missing_base_collection_is_not_an_empty_manifest(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        original = pr.data["base"]
        (reward_repo / "cygnus/reward/formula.py").write_text("class RewardFormula: pass")
        pr.commit()
        pr.data["base"] = pr.revision()
        FacadeHarness().git(reward_repo, "checkout", original["sha"], "--", "cygnus/reward/formula.py")
        pr.commit()
        assert "base manifest" in pr.report()["errors"][0]

    def test_archived_verifier_needs_no_dev_dependencies_to_collect_cli_bindings(self):
        monkeypatch = self.enterContext(pytest.MonkeyPatch.context())
        root = self._locked_repo(self._reward_repo(), monkeypatch)
        cli = root / "cygnus/cli"
        (cli / "proof_policy.json").unlink()  # The original pilot predates policy.
        (cli / "reward_identity.py").write_text(
            "import pytest\nimport unavailable_dev_plugin\n"
            "from microscopium import CheckRunner, Manifest, SpecRegistry, SuiteResult, Verdict\n"
        )
        (cli / "pilot.py").write_text(
            "from microscopium import check as bind\n"
            "from cygnus.reward.formula import _REWARD_IDENTITY, Relation\n"
            "class Pilot:\n"
            "    @property\n"
            "    @bind(_REWARD_IDENTITY, relation=Relation('pilot.value', 'Pilot value'))\n"
            "    def value(self): return 1\n"
        )
        pr = PullRequest(root)
        pr.commit()
        monkeypatch.chdir(root)
        for isolated in (True, False):
            with self.subTest(isolated=isolated):
                manifest, _ = ProofReview().snapshot(pr.data["head"]["sha"], isolated=isolated)
                assert {row["id"] for row in manifest.relations} == {
                    "reward.brier_term", "reward.compose", "pilot.value",
                }

    def test_removed_dependency_still_collects_complete_base_manifest(self):
        monkeypatch = self.enterContext(pytest.MonkeyPatch.context())
        locked_repo = self._locked_repo(self._reward_repo(), monkeypatch)
        pr = PullRequest(locked_repo)
        source = locked_repo / "cygnus/reward/formula.py"
        original = source.read_text()
        source.write_text(original.replace("from microscopium", "import legacy\nfrom microscopium"))
        pr.commit()
        pr.data["base"] = pr.revision()
        source.write_text(original.replace('id="reward.compose"', 'id="reward.new"'))
        project = locked_repo / "pyproject.toml"
        project.write_text(project.read_text().split("dependencies")[0])
        subprocess.run(["uv", "lock"], cwd=locked_repo, check=True)
        pr.commit()
        (locked_repo.parent / "legacy.py").write_text("raise RuntimeError('leaked PYTHONPATH')")
        monkeypatch.setenv("PYTHONPATH", str(locked_repo.parent))
        monkeypatch.setenv("VIRTUAL_ENV", sys.prefix)
        report = pr.report()
        assert set(report["unexplained"]) == {
            "reward.compose", "reward.new", "gate.pyproject.toml", "gate.uv.lock",
        }
        changes = {row["id"]: row["kinds"] for row in report["changes"]}
        assert changes["reward.compose"] == ["removed"]
        assert changes["reward.new"] == ["added"]

    def test_unusable_base_cannot_fall_back_to_head_or_partial_collection(self):
        for problem in ["stale lock", "head-only import"]:
            with self.subTest(problem=problem):
                monkeypatch = self.enterContext(pytest.MonkeyPatch.context())
                locked_repo = self._locked_repo(self._reward_repo(), monkeypatch)
                pr = PullRequest(locked_repo)
                project = locked_repo / "pyproject.toml"
                original = project.read_text()
                module = locked_repo / "cygnus/extra.py"
                if problem == "stale lock":
                    project.write_text(original.replace('version = "1"', 'version = "2"'))
                else:
                    module.write_text("import microscopium\nimport pytest\n")
                pr.commit()
                pr.data["base"] = pr.revision()
                module.unlink(missing_ok=True)
                project.write_text(original + "# head\n")
                pr.commit()
                report = pr.report()
                assert report["changes"] == [] and report["approval"]["decision"] == "unavailable"
                assert pr.data["base"]["sha"] in report["errors"][0]
                assert ("locked dependencies" if problem == "stale lock" else "pytest") in report["errors"][0]

    def test_hidden_author_notes_do_not_explain_changes(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        (reward_repo / "tests/reward/test_reward_identity.py").unlink()
        pr.commit()
        note = "Proof-review: reward.compose,reward.brier_term | replaced | https://example.org/tests"
        pr.data["body"] = f"<!-- template\n{note}\n-->"
        assert set(pr.report()["unexplained"]) == {"reward.compose", "reward.brier_term"}

    def test_review_rejects_invalid_policy_owner(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        policy = reward_repo / "cygnus/cli/proof_policy.json"
        data = {"python": [{"targets": ["cygnus.x"], "owner": "#9999", "reason": "unknown"}], "lean": []}
        policy.write_text(json.dumps(data))
        pr.commit()
        assert "invalid classification" in str(pr.report()["errors"])

    def test_gate_only_edit_requires_explanation_and_current_approval(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        with (reward_repo / "cygnus/cli/proof_review.py").open("a") as stream:
            stream.write("\n# Review policy change\n")
        pr.commit()
        assert pr.report()["unexplained"] == ["gate.proof_review"]
        pr.data["body"] = "Proof-review: gate.proof_review | document policy | https://example.org/check"
        assert pr.report()["errors"] == ["missing independent approval for current head"]
        pr.data["reviews"] = [pr.approval()]
        assert pr.report(0)["passed"]

    def test_package_initializer_alone_needs_its_own_explanation_and_current_approval(self):
        for filename, change_id in (
            ("cygnus/__init__.py", "gate.cygnus.__init__.py"),
            ("cygnus/cli/__init__.py", "gate.cygnus.cli.__init__.py"),
        ):
            with self.subTest(filename=filename):
                root = self._reward_repo()
                pr = PullRequest(root)
                with (root / filename).open("a") as stream:
                    stream.write("\nPACKAGE_MARKER = True\n")
                pr.commit()
                pr.data["reviews"] = [pr.approval()]
                pr.data["body"] = "Proof-review: gate.unknown | marker only | https://example.org/check"
                report = pr.report()
                assert report["unexplained"] == [change_id]
                assert report["errors"] == ["missing rationale or evidence"]
                pr.data["body"] = f"Proof-review: {change_id} | marker only | https://example.org/check"
                pr.data["reviews"] = []
                assert pr.report()["errors"] == ["missing independent approval for current head"]
                pr.data["reviews"] = [pr.approval()]
                assert pr.report(0)["passed"]

    def test_added_and_removed_package_initializers_in_proof_inputs_require_review(self):
        root = self._reward_repo()
        pr = PullRequest(root)
        (root / "cygnus/reward/__init__.py").unlink()
        for package in (".", "proofs", "proofs/tools", "tests", "tests/reward", "tests/audit", "examples"):
            (root / package).mkdir(exist_ok=True)
            (root / package / "__init__.py").touch()
        pr.commit()
        assert set(pr.report()["unexplained"]) == {
            "gate.__init__.py", "gate.cygnus.reward.__init__.py", "gate.proofs.__init__.py",
            "gate.proofs.tools.__init__.py", "gate.tests.__init__.py",
            "gate.tests.reward.__init__.py", "gate.tests.audit.__init__.py",
        }

    def test_new_validation_workflow_requires_review(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        workflow = reward_repo / ".github/workflows/validate.yml"
        workflow.parent.mkdir(parents=True)
        workflow.write_text("name: Validate\n")
        pr.commit()
        assert pr.report()["unexplained"] == ["gate.validate_workflow"]

    def test_validation_facade_dependencies_require_review(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        paths = {
            ".github/scripts/check_support.py": "gate.check_support",
            ".github/scripts/validate.py": "gate.validate",
            "proofs/tools/prepare_proofs.py": "gate.prepare_proofs",
            "cygnus/cli/reward_identity.py": "gate.reward_identity",
            "cygnus/cli/proof_policy.py": "gate.proof_policy",
            "cygnus/cli/proof_bindings.py": "gate.proof_bindings",
            "cygnus/cli/proof_inventory.py": "gate.proof_inventory",
            "cygnus/cli/proof_approval.py": "gate.proof_approval",
            "tests/test_validate.py": "gate.tests.test_validate.py",
        }
        for filename in paths:
            source = reward_repo / filename
            source.parent.mkdir(parents=True, exist_ok=True)
            with source.open("a") as stream:
                stream.write("# changed validation\n")
        pr.commit()
        report = pr.report()
        assert set(report["unexplained"]) == set(paths.values())
        assert "missing independent approval for current head" in report["errors"]

    def test_shared_fixtures_and_pytest_configuration_require_review(self):
        monkeypatch = self.enterContext(pytest.MonkeyPatch.context())
        locked_repo = self._locked_repo(self._reward_repo(), monkeypatch)
        pr = PullRequest(locked_repo)
        for path in ("tests/conftest.py", "tests/reward/conftest.py", "pyproject.toml", "pytest.ini"):
            (locked_repo / path).write_text("# changed selection\n")
        pr.commit()
        assert set(pr.report()["unexplained"]) == {
            "gate.tests.conftest.py", "gate.tests.reward.conftest.py",
            "gate.pyproject.toml", "gate.pytest.ini",
        }

    def test_dependency_and_proof_build_inputs_require_review(self):
        monkeypatch = self.enterContext(pytest.MonkeyPatch.context())
        locked_repo = self._locked_repo(self._reward_repo(), monkeypatch)
        pr = PullRequest(locked_repo)
        (locked_repo / ".python-version").write_text("3.11\n")
        for path in ("uv.lock", "uv.toml", "proofs/lean-toolchain", "proofs/lake-manifest.json",
                     "proofs/lakefile.toml", "proofs/lakefile.lean", "proofs/Frontier.lean"):
            (locked_repo / path).write_text("# changed build inputs\n")
        pr.commit()
        report = pr.report()
        assert set(report["unexplained"]) == {
            "gate..python-version", "gate.uv.lock", "gate.uv.toml", "gate.proofs.lean-toolchain",
            "gate.proofs.lake-manifest.json", "gate.proofs.lakefile.toml",
            "gate.proofs.lakefile.lean", "gate.proofs.Frontier.lean",
        }
        lock, = [row for row in report["changes"] if row["path"] == "uv.lock"]
        assert lock["kinds"] == ["test_infra"]

    def test_frontier_audits_require_review_but_unrelated_tests_do_not(self):
        reward_repo = self._reward_repo()
        pr = PullRequest(reward_repo)
        (reward_repo / "tests/audit").mkdir()
        for path in ("tests/test_proof_sources.py", "tests/audit/test_frontier_reward_identity.py",
                     "tests/audit/test_reward_comparison.py"):
            (reward_repo / path).write_text("# changed tests\n")
        pr.commit()
        assert set(pr.report()["unexplained"]) == {
            "gate.tests.test_proof_sources.py", "gate.tests.audit.test_frontier_reward_identity.py",
        }
