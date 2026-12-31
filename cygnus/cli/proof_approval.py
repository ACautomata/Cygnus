"""Verify GitHub's PR Agent evidence without extracting or running artifact files."""

import base64
import hashlib
import json
import re
import zlib
from datetime import datetime, timezone
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile


class ProofApproval:
    REPOSITORY = "ACautomata/Cygnus"
    REPOSITORY_ID = 1485665405
    WORKFLOW = ".github/workflows/pr-agent.yml"
    WORKFLOW_ID = 443014161
    PRODUCER = {WORKFLOW: "gate.pr_agent_workflow", ".pr_agent.toml": "gate.pr_agent_config"}
    GATE_JOB = "Validate clean structured review"
    GATE_STEP = "Check findings and model risk"
    REQUIRED_STEPS = {
        "PR Agent (GLM, Kimi fallback)": ("PR Agent action step",),
        GATE_JOB: (GATE_STEP, "Publish one-day review gate artifact"),
    }

    def evaluate(self, pr):
        evidence = pr["ci_review"]
        result = {"source": "pr_agent", "decision": "unavailable", "url": None}
        try:
            run = evidence["run"]
            if type(run["id"]) is not int or run["id"] <= 0:
                raise ValueError("Invalid review run ID")
            result.update(url=f"https://github.com/{self.REPOSITORY}/actions/runs/{run['id']}",
                          run_id=run["id"], run_attempt=run["run_attempt"])
            self.validate_run(pr, run)
            artifact = evidence["artifact"]
            result.update(artifact_id=artifact["id"], digest=artifact["digest"])
            self.validate_artifact(run, artifact)
            gate = self.read_gate(artifact, evidence["archive"])
            if (set(gate) != {"version", "proceed", "pr_number", "head_sha", "head_repository"}
                    or type(gate["version"]) is not int or gate["version"] != 1
                    or type(gate["proceed"]) is not bool or type(gate["pr_number"]) is not int
                    or gate["pr_number"] != pr["number"] or gate["head_sha"] != pr["head"]["sha"]
                    or gate["head_repository"] != self.REPOSITORY):
                raise ValueError("Invalid review-gate.json schema or PR identity")
            # proceed routes the independent LOW-only deep review. Proof review
            # uses the original REVIEW input to that same gate.
            result["deep_review_proceed"] = gate["proceed"]
            job = self.review_job(evidence, run, result["url"])
            result.update(review_job_id=job["id"], review_job_url=job["html_url"],
                          review_source=f"clean-review-gate / {self.GATE_STEP} / REVIEW")
            review = self.read_review(evidence, job, gate)
            criteria = self.review_criteria(review)
            result["criteria"] = criteria
            approved = self.proof_approved(criteria)
            result.update(decision="approved" if approved else "rejected",
                          diagnostic="Proof criteria met" if approved else "Proof criteria failed")
        except (KeyError, TypeError, BadZipFile, RuntimeError, zlib.error, EOFError):
            result["diagnostic"] = "Missing or malformed CI review evidence"
        except ValueError as error:
            result["diagnostic"] = str(error)
        return result

    @staticmethod
    def proof_approved(criteria):
        return (criteria["key_issue_count"] == 0 and criteria["security_concerns"] == "no"
                and criteria["relevant_tests"] == "yes" and criteria["risk_level"] in {"low", "medium"})

    def review_job(self, evidence, run, url):
        page = evidence["jobs"]
        jobs = page["jobs"]
        if (not isinstance(jobs, list) or page["total_count"] != len(jobs)
                or len(jobs) != len(self.REQUIRED_STEPS)
                or len({job["id"] for job in jobs}) != len(jobs)):
            raise ValueError("Incomplete or ambiguous review jobs")
        by_name = {job["name"]: job for job in jobs}
        for name, steps in self.REQUIRED_STEPS.items():
            job = by_name[name]
            if (type(job["id"]) is not int or job["id"] <= 0
                    or job["html_url"] != f"{url}/job/{job['id']}"
                    or job["workflow_name"] != "PR Agent" or job["head_sha"] != run["head_sha"]
                    or type(job["run_id"]) is not int or job["run_id"] != run["id"]
                    or type(job["run_attempt"]) is not int or job["run_attempt"] != run["run_attempt"]
                    or job["status"] != "completed" or job["conclusion"] != "success"):
                raise ValueError(f"Missing successful {name} job on this review attempt")
            for step in steps:
                matching = [row for row in job["steps"] if row["name"] == step]
                if (len(matching) != 1 or matching[0]["status"] != "completed"
                        or matching[0]["conclusion"] != "success"):
                    raise ValueError(f"Missing unique successful review step: {step}")
        gate = by_name[self.GATE_JOB]
        if type(evidence["review_job_id"]) is not int or evidence["review_job_id"] != gate["id"]:
            raise ValueError("Wrong review job log")
        return gate

    @staticmethod
    def runner_lines(encoded, job):
        data = base64.b64decode(encoded, validate=True)
        if len(data) > 1048576 or not data.endswith(b"\n"):
            raise ValueError("Missing, oversized or truncated review log")
        lines = []
        recorded = None
        for line in data.decode("utf-8-sig").split("\n")[:-1]:
            timestamp, _, message = line.partition(" ")
            if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z", timestamp):
                raise ValueError("Malformed timestamped review log")
            lines.append(message.removesuffix("\r"))
            if message.startswith("  REVIEW:"):
                if recorded is not None:
                    raise ValueError("Ambiguous REVIEW input")
                recorded = datetime.fromisoformat(timestamp).replace(microsecond=0)
        if (recorded is None or recorded < datetime.fromisoformat(job["started_at"])
                or recorded > datetime.fromisoformat(job["completed_at"])):
            raise ValueError("Missing REVIEW input within the gate job")
        return lines

    def read_review(self, evidence, job, gate):
        """Read only the runner's environment block, before the gate script runs."""
        lines = self.runner_lines(evidence["review_log"], job)
        start = "##[group]Run set -euo pipefail"
        name = f"Complete job name: {self.GATE_JOB}"
        if lines.count(name) != 1 or lines.count(start) != 1:
            raise ValueError("Expected one review gate job and step")
        upload = ["##[group]Run actions/upload-artifact@v4", "with:",
                  "  name: " + evidence["artifact"]["name"], "  path: review-gate.json"]
        first = lines.index(start)
        try:
            last = lines.index("##[endgroup]", first)
            upload_end = lines.index("##[endgroup]", last + 1 + len(upload))
        except ValueError:
            raise ValueError("Truncated review or upload step") from None
        if (lines.index(name) + 1 != first or last < first + 5
                or lines[last - 4:last - 2] != ["shell: /usr/bin/bash -e {0}", "env:"]
                or not lines[last - 2].startswith("  REVIEW: ")
                or lines[last - 1] != f"  HEAD_REPOSITORY: {self.REPOSITORY}"
                or lines[last + 1:last + 1 + len(upload)] != upload
                or "Cleaning up orphan processes" not in lines[upload_end + 1:]):
            raise ValueError("Missing runner REVIEW environment or artifact upload")
        script = lines[first + 1:last - 4]
        if (not any(f"--argjson pr_number '{gate['pr_number']}'" in line for line in script)
                or not any(f"--arg head_sha '{gate['head_sha']}'" in line for line in script)):
            raise ValueError("Review log does not match PR or head")
        try:
            return json.loads(lines[last - 2].removeprefix("  REVIEW: "),
                              object_pairs_hook=self.unique_keys, parse_constant=self.invalid_constant)
        except ValueError:
            raise ValueError("Malformed or ambiguous REVIEW JSON") from None

    @staticmethod
    def invalid_constant(_):
        raise ValueError("Invalid JSON constant")

    def review_criteria(self, review):
        if not isinstance(review, dict) or not isinstance(review.get("key_issues_to_review"), list):
            raise ValueError("Expected a structured review with a key_issues_to_review array")
        criteria = {"key_issue_count": len(review["key_issues_to_review"])}
        for field in ("security_concerns", "relevant_tests", "risk_level"):
            value = review.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing or malformed review field: {field}")
            value = value.strip().lower()
            allowed = {"low", "medium", "high"} if field == "risk_level" else {"yes", "no"}
            # Never echo free-form model findings or the job log into reports.
            criteria[field] = value if value in allowed else "other"
        return criteria

    def validate_run(self, pr, run):
        if (run["workflow_id"] != self.WORKFLOW_ID or run["path"] != self.WORKFLOW
                or run["event"] != "pull_request"):
            raise ValueError("Untrusted review workflow or event")
        if (run["status"] != "completed" or run["conclusion"] != "success"
                or type(run["run_attempt"]) is not int or run["run_attempt"] < 1):
            raise ValueError("Latest review run has not completed successfully")
        repos = (pr["base"]["repo"], pr["head"]["repo"], run["repository"], run["head_repository"])
        if any(repo["id"] != self.REPOSITORY_ID or repo["full_name"] != self.REPOSITORY
               for repo in repos):
            raise ValueError("Review requires a same-repository PR")
        linked = [row for row in run["pull_requests"] if row["number"] == pr["number"]]
        if (type(pr["number"]) is not int or pr["number"] <= 0 or len(linked) != 1
                or run["head_sha"] != pr["head"]["sha"] or run["head_branch"] != pr["head"]["ref"]):
            raise ValueError("Review run is for a different PR or head")
        for side in ("base", "head"):
            ref = linked[0][side]
            if (ref["repo"]["id"] != self.REPOSITORY_ID or ref["sha"] != pr[side]["sha"]
                    or ref["ref"] != pr[side]["ref"]):
                raise ValueError(f"Review run differs from PR {side}")

    def validate_artifact(self, run, artifact):
        owner = artifact["workflow_run"]
        if (type(artifact["id"]) is not int or artifact["id"] <= 0
                or artifact["name"] != f"pr-agent-review-gate-{run['id']}"
                or owner["id"] != run["id"] or owner["head_sha"] != run["head_sha"]
                or owner["head_branch"] != run["head_branch"]
                or owner["repository_id"] != self.REPOSITORY_ID
                or owner["head_repository_id"] != self.REPOSITORY_ID):
            raise ValueError("Artifact does not belong to the review run")
        started = datetime.fromisoformat(run["run_started_at"])
        created = datetime.fromisoformat(artifact["created_at"])
        finished = datetime.fromisoformat(run["updated_at"])
        now = datetime.now(timezone.utc)
        if (artifact["expired"] is not False or now >= datetime.fromisoformat(artifact["expires_at"])
                or not started <= created <= finished <= now):
            raise ValueError("Artifact expired or outside the latest run attempt")

    def read_gate(self, artifact, encoded):
        data = base64.b64decode(encoded, validate=True)
        if len(data) != artifact["size_in_bytes"] or len(data) > 16384:
            raise ValueError("CI review artifact size mismatch")
        if artifact["digest"] != "sha256:" + hashlib.sha256(data).hexdigest():
            raise ValueError("CI review artifact digest mismatch")
        with ZipFile(BytesIO(data)) as archive:
            members = archive.infolist()
            if (len(members) != 1 or members[0].orig_filename != "review-gate.json"
                    or members[0].compress_type not in {ZIP_STORED, ZIP_DEFLATED}
                    or members[0].file_size > 4096):
                raise ValueError("Expected only a small review-gate.json")
            return json.loads(archive.read(members[0]), object_pairs_hook=self.unique_keys)

    @staticmethod
    def unique_keys(pairs):
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError("Duplicate key in review JSON")
        return record
