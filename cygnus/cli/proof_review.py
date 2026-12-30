"""Compare committed proof manifests with the PR's independent review record."""

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from microscopium import Manifest

if __package__:
    from cygnus.cli.proof_approval import ProofApproval
    from cygnus.cli.proof_policy import ProofPolicy
else:
    from proof_approval import ProofApproval
    from proof_policy import ProofPolicy


class ProofReview:
    TRUSTED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
    DEPENDENCY_INPUTS = {"pyproject.toml", "uv.lock", "uv.toml", ".python-version"}
    TEST_INFRA = DEPENDENCY_INPUTS | {
        "conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml",
        "tox.ini", "setup.cfg",
    }
    PROOF_INPUTS = {
        "proofs/lean-toolchain", "proofs/lake-manifest.json", "proofs/lakefile.toml",
        "proofs/lakefile.lean", "proofs/Frontier.lean", "tests/test_proof_sources.py",
        "tests/test_validate.py",
        "__init__.py",  # pytest imports parent packages during collection.
    }
    GATES = {
        f"cygnus/cli/{name}.py": f"gate.{name}"
        for name in (
            "proof_review", "proof_approval", "proof_bindings", "proof_policy", "proof_inventory",
            "reward_identity",
        )
    }
    GATES.update({
        "proofs/tools/prepare_proofs.py": "gate.prepare_proofs",
        ".github/scripts/validate.py": "gate.validate",
        ".github/scripts/check_support.py": "gate.check_support",
        ".github/workflows/validate.yml": "gate.validate_workflow",
    })
    GATES.update(ProofApproval.PRODUCER)

    def snapshot(self, sha, *, isolated=False):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "source.tar"
            root = Path(directory) / "source"
            subprocess.run(["git", "archive", "-o", str(archive), sha], check=True)
            with tarfile.open(archive) as files:
                files.extractall(root, filter="data")
            env = os.environ.copy()
            for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
                env.pop(name, None)
            python = sys.executable
            if isolated:
                venv = Path(directory) / "venv"
                sync = subprocess.run(
                    ["uv", "sync", "--locked", "--no-default-groups", "--no-install-project"],
                    cwd=root, env=env | {"UV_PROJECT_ENVIRONMENT": str(venv)},
                    capture_output=True, text=True,
                )
                if sync.returncode:
                    raise ValueError(f"locked dependencies unavailable for {sha}: {sync.stderr}")
                python = str(venv / "bin/python")
            # Always use the same collector, including on pre-inventory commits.
            script = Path(__file__).resolve().with_name("proof_bindings.py")
            process = subprocess.run(
                [python, "-I", "-c", "import runpy,sys; sys.path.insert(0, ''); "
                 "runpy.run_path(sys.argv[1], run_name='__main__')", str(script)],
                cwd=root, env=env, capture_output=True, text=True,
            )
            if process.returncode:
                raise ValueError(f"manifest unavailable for {sha}: {process.stderr}")
            policy = ProofPolicy().load(root) if (root / ProofPolicy.FILE).exists() else None
            return Manifest.from_json(process.stdout), policy

    def policy_changes(self, before, after):
        for side in ProofPolicy.SIDES:
            old = before[side] if before is not None else {}
            new = after[side] if after is not None else {}
            if before is None and new:
                yield {"id": f"policy.{side}.bootstrap", "kinds": ["policy"],
                       "before": None, "after": new}
                continue
            for name in sorted(old.keys() | new.keys()):
                if old.get(name) != new.get(name):
                    yield {"id": f"policy.{side}.{name}", "kinds": ["policy"],
                           "before": old.get(name), "after": new.get(name)}

    def explanations(self, body):
        notes = {}
        visible = re.sub(r"<!--.*?(?:-->|\Z)", " ", body or "", flags=re.DOTALL)
        for line in visible.splitlines():
            if not line.startswith("Proof-review:"):
                continue
            fields = line.removeprefix("Proof-review:").split("|")
            if len(fields) != 3:
                continue
            ids, reason, evidence = map(str.strip, fields)
            if reason and re.fullmatch(r"https://[^/\s]+/\S+", evidence):
                for key in ids.split(","):
                    notes[key.strip()] = {"reason": reason, "evidence": evidence}
        return notes

    def human_reviews(self, pr):
        author = pr["user"]["login"].strip().casefold()
        author_id = pr["user"].get("id")
        if not author:
            raise ValueError("missing PR author")
        latest = {}
        # REST reviews arrive chronologically. Comments do not supersede decisions.
        for review in pr["reviews"]:
            user = review["user"]
            login = user["login"].strip().casefold()
            reviewer_id = user.get("id")
            if (not login or login == author or user.get("type") != "User"
                    or (reviewer_id is not None and reviewer_id == author_id)):
                continue
            if review["state"] in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
                latest[reviewer_id if reviewer_id is not None else login] = review
        return [row for row in latest.values() if row["state"] != "DISMISSED"
                and row.get("author_association") in self.TRUSTED_ASSOCIATIONS
                and row["commit_id"] == pr["head"]["sha"]]

    def approval(self, pr, report):
        reviews = self.human_reviews(pr)
        report["approved_by"] = sorted(row["user"]["login"] for row in reviews
                                       if row["state"] == "APPROVED")
        for row in reviews:
            if row["state"] == "CHANGES_REQUESTED":
                return {"source": "github_review", "decision": "changes_requested",
                        "url": row.get("html_url"),
                        "diagnostic": "Changes requested by " + row["user"]["login"]}
        if reviews:
            return {"source": "github_review", "decision": "approved",
                    "url": reviews[-1].get("html_url"),
                    "diagnostic": "Approved by " + ", ".join(report["approved_by"])}
        if any(row.get("path") in ProofApproval.PRODUCER for row in report["changes"]):
            return {"source": "pr_agent", "decision": "unavailable", "url": None,
                    "diagnostic": "Review producer changed, human approval required"}
        if "ci_review" in pr:
            return ProofApproval().evaluate(pr)
        return {"source": "none", "decision": "unavailable", "url": None,
                "diagnostic": "No current independent human approval"}

    def source_changes(self, before, after, paths):
        changes = {row["id"]: row for row in before.diff(after)["changes"]}
        for row in before.relations:
            files = paths.intersection(test.split("::")[0] for test in row["tests"])
            if files:
                change = changes.setdefault(row["id"], {
                    "id": row["id"], "before": row, "after": row, "kinds": [],
                })
                change["kinds"].append("test_source")
                change["changed_test_files"] = sorted(files)
        result = list(changes.values())
        for path in sorted(paths.intersection(self.GATES)):
            result.append({"id": self.GATES[path], "kinds": ["gate_source"], "path": path})
        for path in sorted(paths):
            if (Path(path).name in self.TEST_INFRA or path in self.PROOF_INPUTS
                    or (path.startswith(("cygnus/", "proofs/", "tests/"))
                        and path.endswith("/__init__.py"))
                    or re.fullmatch(r"tests/audit/test_frontier_[^/]+\.py", path)):
                result.append({"id": "gate." + path.replace("/", "."),
                               "kinds": ["test_infra"], "path": path})
        return result

    def check(self, pr, report):
        for side in ("base", "head"):
            sha = pr[side]["sha"]
            report[side] = sha
            if not re.fullmatch("[0-9a-f]{40}", sha) or subprocess.run(
                ["git", "cat-file", "-e", sha + "^{commit}"], capture_output=True
            ).returncode:
                raise ValueError(f"{side} unavailable: {sha}")
        if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != report["head"]:
            raise ValueError("PR head differs from checkout")

        # Approval is bound to the event base, while only changes since the fork belong to the PR.
        bases = subprocess.run(
            ["git", "merge-base", "--all", report["base"], report["head"]],
            capture_output=True, text=True,
        )
        if bases.returncode or len(bases.stdout.splitlines()) != 1:
            raise ValueError("PR requires a unique merge base")
        report["merge_base"] = bases.stdout.strip()
        paths = set(subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", report["merge_base"], report["head"]],
            text=True,
        ).split("\0"))
        before, base_policy = self.snapshot(
            report["merge_base"], isolated=bool(paths & self.DEPENDENCY_INPUTS),
        )
        if not before.relations:
            raise ValueError("base manifest contains no proof relations")
        after, head_policy = self.snapshot(report["head"])
        changes = report["changes"] = self.source_changes(before, after, paths)
        changes.extend(self.policy_changes(base_policy, head_policy))
        if base_policy is not None and head_policy is None:
            report["errors"].append("coverage policy removed")
        notes = self.explanations(pr["body"])
        for row in changes:
            row["explanation"] = notes.get(row["id"])
        report["approval"] = self.approval(pr, report)
        report["unexplained"] = [row["id"] for row in changes if not row["explanation"]]
        if changes and report["approval"]["decision"] == "changes_requested":
            report["errors"].append("independent reviewer requested changes on current head")
        elif changes and report["approval"]["decision"] != "approved":
            report["errors"].append("missing independent approval for current head")
        if report["unexplained"]:
            report["errors"].append("missing rationale or evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", required=True, type=Path)
    args = parser.parse_args()
    report = {"schema_version": 1, "changes": [], "errors": [],
              "approval": {"source": "none", "decision": "unavailable", "url": None,
                           "diagnostic": "Review could not be evaluated"}}
    try:
        ProofReview().check(json.loads(args.pr.read_text()), report)
    except Exception as error:
        report["errors"].append(str(error))
    report["passed"] = not report["errors"]
    path = Path("reports/proof-review.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    approval = report["approval"]
    summary = (f"Independent review: {approval['source']} — {approval['decision']} "
               f"({approval['diagnostic']}) {approval['url'] or ''}").rstrip()
    if "deep_review_proceed" in approval:
        summary += f"\n\nDeep review: proceed={str(approval['deep_review_proceed']).lower()}"
    if "review_source" in approval:
        summary += f"\n\n{approval['review_source']} — {approval['review_job_url']}"
    if "criteria" in approval:
        summary += "\n\nProof criteria: " + ", ".join(
            f"{name}={value}" for name, value in approval["criteria"].items()
        )
    print(summary)
    lines = ["# Proof review", "", "Passed" if report["passed"] else "Blocked",
             f"Event base {report.get('base')}",
             f"Merge base {report.get('merge_base')} → head {report.get('head')}",
             summary, ""]
    lines.extend(f"- {error}" for error in report["errors"])
    for change in report["changes"]:
        note = change.get("explanation")
        evidence = f"{note['reason']} {note['evidence']}" if note else "missing explanation"
        lines.append(f"- `{change['id']}` ({', '.join(change['kinds'])}) — {evidence}")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
