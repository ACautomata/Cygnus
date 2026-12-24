"""Completion protocol, PR template, and requirement-to-runtime trace gate.

These tests drive the ``requirement-trace`` check through the shared
validation facade in temporary repository roots, inspect the pull-request
template and completion protocol as a maintainer and reviewer read them, and
prove that disconnecting a traced production caller fails the check even when
the component-level tests still pass.  Everything runs offline in temporary
directories.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / "scripts" / "validate.py"
TRACE_MODULE = ROOT / "scripts" / "requirement_trace.py"
TRACE_DOC = ROOT / "docs" / "agents" / "requirement-to-runtime-trace.md"
COMPLETION_DOC = ROOT / "docs" / "agents" / "completion-protocol.md"
PR_TEMPLATE = ROOT / ".github" / "pull_request_template.md"
AGENTS = ROOT / "AGENTS.md"
WORKFLOW = ROOT / ".github" / "workflows" / "validate.yml"
LAUNCHER = ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
REWARD_ENTRY = ROOT / "cygnus" / "adapters" / "reward_entry.py"
VERL_REWARD = ROOT / "cygnus" / "adapters" / "verl_reward.py"
CONTRACT_TEST = ROOT / "tests" / "adapters" / "test_launcher_plan_contract.py"
FENCE_OPEN = "```json requirement-runtime-trace"
FENCE_CLOSE = "```"


class TraceRepo:
    """A temporary repository root carrying the real facade and trace inputs."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "repo"
        (self.root / "scripts").mkdir(parents=True)
        (self.root / "tests").mkdir(parents=True)
        for name in (
            "validate.py",
            "check_support.py",
            "contribution_policy.py",
            "doc_layout.py",
            "python_standards.py",
            "proof_counts.py",
            "requirement_trace.py",
        ):
            shutil.copy(ROOT / "scripts" / name, self.root / "scripts" / name)
        self.copy("docs/agents/requirement-to-runtime-trace.md")
        # These focused facade fixtures mutate the original two-arm chain.
        # The repository-level test below validates every production entry.
        payload = self.trace_payload()
        payload["requirements"] = [
            requirement
            for requirement in payload["requirements"]
            if requirement["id"] == "two-arm-launcher-selection"
        ]
        self.write_trace_payload(payload)
        self.copy("scripts/launch_rubric_rlcr_cygnus.sh")
        self.copy("cygnus/adapters/reward_entry.py")
        self.copy("cygnus/adapters/verl_reward.py")
        self.copy("tests/adapters/test_launcher_plan_contract.py")

    def copy(self, relative: str) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, target)
        return target

    def write(self, relative: str, text: str) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def read(self, relative: str) -> str:
        return (self.root / relative).read_text(encoding="utf-8")

    def replace(self, relative: str, old: str, new: str) -> None:
        source = self.read(relative)
        mutated = source.replace(old, new)
        assert mutated != source, f"mutation did not change {relative}"
        self.write(relative, mutated)

    def trace_payload(self) -> dict:
        text = self.read("docs/agents/requirement-to-runtime-trace.md")
        start = text.index(FENCE_OPEN) + len(FENCE_OPEN)
        end = text.index(FENCE_CLOSE, start)
        return json.loads(text[start:end])

    def write_trace_payload(self, payload: dict) -> None:
        path = self.root / "docs/agents/requirement-to-runtime-trace.md"
        text = path.read_text(encoding="utf-8")
        start = text.index(FENCE_OPEN) + len(FENCE_OPEN)
        end = text.index(FENCE_CLOSE, start)
        replacement = "\n" + json.dumps(payload, indent=2) + "\n"
        path.write_text(text[:start] + replacement + text[end:], encoding="utf-8")

    def run_check(self) -> tuple[subprocess.CompletedProcess[str], dict]:
        result = subprocess.run(
            [
                sys.executable,
                str(self.root / "scripts" / "validate.py"),
                "--scope",
                "full",
                "--check",
                "requirement-trace",
                "--json",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.stdout.strip(), result.stderr
        payload = json.loads(result.stdout)
        assert [check["name"] for check in payload["checks"]] == ["requirement-trace"]
        return result, payload["checks"][0]


def test_repository_requirement_trace_check_passes() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATE),
            "--scope",
            "full",
            "--check",
            "requirement-trace",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    check = payload["checks"][0]
    assert check["status"] == "passed"
    assert "two-arm" in check["output"]


def test_trace_check_is_skipped_when_no_trace_document_exists(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    (repo.root / "docs/agents/requirement-to-runtime-trace.md").unlink()

    result, check = repo.run_check()

    assert result.returncode == 0
    assert check["status"] == "skipped"
    assert check["reason"]


def test_disconnecting_the_traced_production_caller_fails_the_trace_check(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    repo.replace(
        "scripts/launch_rubric_rlcr_cygnus.sh",
        'export CYGNUS_REWARD_SHAPE="${REWARD_SHAPE}"',
        ": # disconnected reward shape export",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "CYGNUS_REWARD_SHAPE" in check["output"]


def test_disconnecting_the_recipe_render_call_fails_the_trace_check(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    repo.replace(
        "scripts/launch_rubric_rlcr_cygnus.sh",
        '"${RECIPE_PATH}" "${RECIPE_MODE_ARGS[@]}" "${REWARD_ARGS[@]}" > "${RECIPE_RENDER}"',
        '"${RECIPE_PATH}" "${RECIPE_MODE_ARGS[@]}" > "${RECIPE_RENDER}"',
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "render_verl_recipe" in check["output"]


def test_a_missing_traced_production_entry_fails_the_trace_check(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    (repo.root / "scripts/launch_rubric_rlcr_cygnus.sh").unlink()

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "launch_rubric_rlcr_cygnus.sh" in check["output"]


def test_a_missing_traced_test_fails_the_trace_check(tmp_path: Path) -> None:
    repo = TraceRepo(tmp_path)
    repo.replace(
        "tests/adapters/test_launcher_plan_contract.py",
        "def test_the_paper_arm_plan_renders_its_recipe_and_shared_record(",
        "def test_renamed_paper_arm_plan_contract(",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert (
        "test_the_paper_arm_plan_renders_its_recipe_and_shared_record"
        in check["output"]
    )


def test_a_traced_test_that_does_not_exercise_the_entry_fails_the_trace_check(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    repo.write(
        "tests/adapters/test_launcher_plan_contract.py",
        "def test_the_paper_arm_plan_renders_its_recipe_and_shared_record():\n"
        "    assert True\n",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "does not reference" in check["output"]


def test_a_component_whose_only_caller_is_a_test_cannot_be_runtime_complete(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    payload = repo.trace_payload()
    requirement = payload["requirements"][0]
    requirement["production_entry"] = {
        "path": "tests/adapters/test_launcher_plan_contract.py",
        "markers": ["LAUNCHER"],
    }
    requirement["call_chain"][0]["path"] = (
        "tests/adapters/test_launcher_plan_contract.py"
    )
    repo.write_trace_payload(payload)

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "tests/" in check["output"]
    assert "runtime complete" in check["output"]


def test_a_call_chain_component_with_only_test_callers_fails_the_trace_check(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    repo.write("scripts/orphan_component.py", 'ORPHAN_MARKER = "orphan"\n')
    repo.write(
        "tests/adapters/test_orphan_component.py",
        "from scripts.orphan_component import ORPHAN_MARKER\n",
    )
    payload = repo.trace_payload()
    payload["requirements"][0]["call_chain"].append(
        {
            "step": "orphan component",
            "path": "scripts/orphan_component.py",
            "marker": "ORPHAN_MARKER",
        }
    )
    repo.write_trace_payload(payload)

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "orphan_component.py" in check["output"]
    assert "production caller" in check["output"]


def test_an_added_patch_import_counts_as_a_production_caller(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    repo.copy("patches/verl/0008-dual-segment-tq-rollout.patch").write_text(
        "--- a/verl/trainer/ppo/v1/agent_loop_tq.py\n"
        "+++ b/verl/trainer/ppo/v1/agent_loop_tq.py\n"
        "@@ -1,0 +1,2 @@\n"
        "+import importlib\n"
        "+# from cygnus.adapters.reward_entry import CommentOnly\n"
        "+from cygnus.adapters.reward_entry import RewardEntryFactory\n"
        "+module = importlib.import_module(\"cygnus.adapters.verl_reward\")\n",
    )
    repo.write(
        "scripts/apply_dcu_patches.sh",
        "git apply patches/verl/0008-dual-segment-tq-rollout.patch\n",
    )

    result, check = repo.run_check()

    assert result.returncode == 0, result.stdout + result.stderr
    assert check["status"] == "passed"


def test_removed_or_commented_patch_imports_do_not_count_as_production_callers(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    repo.write(
        "scripts/comment_only.py",
        "# cygnus.adapters.reward_entry\n",
    )
    repo.replace(
        "cygnus/adapters/verl_reward.py",
        "from cygnus.adapters.reward_entry import AbsentScorer, RewardEntryFactory",
        "# disconnected reward entry",
    )
    repo.replace(
        "scripts/launch_rubric_rlcr_cygnus.sh",
        "import cygnus.adapters.verl_reward",
        "pass  # disconnected precheck",
    )
    repo.copy("patches/verl/0008-dual-segment-tq-rollout.patch").write_text(
        "--- a/verl/trainer/ppo/v1/agent_loop_tq.py\n"
        "+++ b/verl/trainer/ppo/v1/agent_loop_tq.py\n"
        "@@ -1,0 +1,2 @@\n"
        "-from cygnus.adapters.reward_entry import RewardEntryFactory\n"
        "+# from cygnus.adapters.reward_entry import CommentOnly\n"
        "+# importlib.import_module(\"cygnus.adapters.verl_reward\")\n",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "cygnus/adapters/reward_entry.py" in check["output"]
    assert "no production caller" in check["output"]


def test_a_comment_mention_does_not_count_as_a_production_caller(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    source = repo.read("cygnus/adapters/verl_reward.py")
    tree = ast.parse(source)
    import_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "cygnus.adapters.reward_entry"
    )
    repo.replace(
        "cygnus/adapters/verl_reward.py",
        ast.get_source_segment(source, import_node),
        "# production reward-entry import disconnected",
    )
    repo.write(
        "scripts/comment_only.py",
        "# cygnus.adapters.reward_entry\n# reward_entry.py\n",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "cygnus/adapters/reward_entry.py" in check["output"]
    assert "no production caller" in check["output"]


def test_a_shell_comment_mention_does_not_count_as_a_production_caller(
    tmp_path: Path,
) -> None:
    repo = TraceRepo(tmp_path)
    repo.replace(
        "scripts/launch_rubric_rlcr_cygnus.sh",
        'reward.reward_manager.module.path="${REPO_ROOT}/cygnus/adapters/verl_reward.py"',
        '# reward.reward_manager.module.path="${REPO_ROOT}/cygnus/adapters/verl_reward.py"',
    )
    repo.replace(
        "scripts/launch_rubric_rlcr_cygnus.sh",
        "import cygnus.adapters.verl_reward",
        "pass  # cygnus.adapters.verl_reward",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "cygnus/adapters/verl_reward.py" in check["output"]
    assert "no production caller" in check["output"]


def test_the_two_arm_requirement_is_fully_traced() -> None:
    text = TRACE_DOC.read_text(encoding="utf-8")
    start = text.index(FENCE_OPEN) + len(FENCE_OPEN)
    end = text.index(FENCE_CLOSE, start)
    payload = json.loads(text[start:end])

    requirement = next(
        entry
        for entry in payload["requirements"]
        if entry["id"] == "two-arm-launcher-selection"
    )
    assert requirement["production_entry"]["path"] == (
        "scripts/launch_rubric_rlcr_cygnus.sh"
    )
    chain_paths = [step["path"] for step in requirement["call_chain"]]
    assert chain_paths[0] == "scripts/launch_rubric_rlcr_cygnus.sh"
    assert "cygnus/adapters/reward_entry.py" in chain_paths
    assert "cygnus/adapters/verl_reward.py" in chain_paths
    chain_text = "\n".join(step["marker"] for step in requirement["call_chain"])
    for expected in (
        "REWARD_SHAPE=bimodal",
        "render_verl_recipe.py",
        "check_arm_symmetry.py",
        "CYGNUS_REWARD_SHAPE",
        "CYGNUS_REWARD_TAU",
    ):
        assert expected in chain_text, expected
    test_names = {test["name"] for test in requirement["tests"]}
    assert "test_the_paper_arm_plan_renders_its_recipe_and_shared_record" in test_names
    assert (
        "test_the_bimodal_arm_plan_renders_its_recipe_and_shared_record" in test_names
    )
    assert "test_the_paper_arm_plan_export_selects_the_paper_reward_shape" in test_names
    assert "test_the_bimodal_arm_plan_export_selects_the_bimodal_shape_and_tau" in (
        test_names
    )
    assert all(
        test["path"] == "tests/adapters/test_launcher_plan_contract.py"
        for test in requirement["tests"]
    )


def test_pr_template_states_all_four_completion_states_and_required_sections() -> None:
    text = PR_TEMPLATE.read_text(encoding="utf-8")
    lowered = text.lower()

    for state in (
        "local implementation complete",
        "integration complete",
        "runtime validation complete",
        "spec complete",
    ):
        assert state in lowered, state

    for section in (
        "actual check scope",
        "checks not run",
        "production paths not validated",
        "pending experiments",
        "remaining tickets",
    ):
        assert section in lowered, section

    assert "docs/agents/completion-protocol.md" in text
    assert "docs/agents/requirement-to-runtime-trace.md" in text


def test_pr_template_blank_is_not_none() -> None:
    text = PR_TEMPLATE.read_text(encoding="utf-8")
    lowered = text.lower()

    assert "blank" in lowered and "omitted" in lowered
    assert 'not "none"' in lowered or "not 'none'" in lowered or "not none" in lowered


def test_completion_protocol_limits_ready_for_review() -> None:
    protocol = COMPLETION_DOC.read_text(encoding="utf-8").lower()

    assert "ready for review" in protocol
    assert "only" in protocol
    assert "runtime validation" in protocol
    assert "spec is complete" in protocol


def test_closing_conditions_separate_code_and_experiment_tickets() -> None:
    protocol = COMPLETION_DOC.read_text(encoding="utf-8").lower()

    assert "code ticket" in protocol
    assert "real experiment ticket" in protocol
    assert "closing keyword" in protocol or "closes #" in protocol
    assert "auto-close" in protocol or "automatically close" in protocol
    assert "experiment evidence" in protocol or "runtime evidence" in protocol
    assert "refs #" in protocol or "part of #" in protocol


def test_completion_protocol_is_durable_agent_navigation() -> None:
    assert COMPLETION_DOC.is_file()
    text = COMPLETION_DOC.read_text(encoding="utf-8").lower()
    for state in (
        "local implementation complete",
        "integration complete",
        "runtime validation complete",
        "spec complete",
    ):
        assert state in text, state
    assert "evidence" in text
    assert "omission is not" in text or "blank" in text
    assert "requirement-to-runtime-trace.md" in text

    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATE),
            "--scope",
            "full",
            "--check",
            "doc-layout",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(result.stdout)["checks"][0]["output"]
    assert "ok: docs/agents/completion-protocol.md [agent-navigation]" in output
    assert (
        "ok: docs/agents/requirement-to-runtime-trace.md [agent-navigation]" in output
    )


def test_agents_md_navigates_to_the_completion_protocol_and_trace() -> None:
    text = AGENTS.read_text(encoding="utf-8")
    referenced = set(re.findall(r"(?:docs|scripts)/[A-Za-z0-9_./-]+", text))

    assert "docs/agents/completion-protocol.md" in referenced
    assert "docs/agents/requirement-to-runtime-trace.md" in referenced
    for relative in sorted(referenced):
        assert (ROOT / relative).exists(), relative


def test_requirement_trace_check_is_registered_in_the_ci_workflow() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    assert "requirement-trace" in {job.get("name", key) for key, job in jobs.items()}
    job = next(
        job for key, job in jobs.items() if job.get("name", key) == "requirement-trace"
    )
    runs = [step.get("run", "") for step in job["steps"]]
    assert any(
        "uv run python scripts/validate.py" in command
        and "--scope full" in command
        and "--check requirement-trace" in command
        for command in runs
    )
