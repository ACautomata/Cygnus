"""Resolve pull-request issue references through the GitHub API.

This is the only network-aware part of the contribution policy.  It turns the
references parsed by :class:`IssueReferenceParser` into :class:`IssueRecord`
values for :class:`PullRequestGate`.  GitHub shares one number space between
issues and pull requests, so a reference is verified with the issue REST
endpoint and cross-checked with the pull-request endpoint.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from contribution_policy import (
    BranchRule,
    ContributionPolicy,
    IssueRecord,
    IssueReference,
    IssueReferenceParser,
    PullRequestGate,
    SubjectRule,
)


class GatewayError(Exception):
    """The GitHub CLI could not answer a reference lookup."""


class GitHubCli:
    """Minimal ``gh api`` wrapper so tests can substitute recorded responses."""

    def __init__(self, repository: str) -> None:
        self.repository = repository

    def request(self, path: str) -> tuple[int, dict]:
        completed = subprocess.run(
            ["gh", "api", path, "--include"],
            capture_output=True,
            text=True,
            check=False,
        )
        head, _, body = completed.stdout.partition("\r\n\r\n")
        if not body:
            head, _, body = completed.stdout.partition("\n\n")
        if not body:
            raise GatewayError(
                f"gh api {path} produced no HTTP response: "
                f"{completed.stderr.strip()}"
            )
        # gh exits non-zero on HTTP errors (e.g. 404) but still prints the
        # status line on stdout with --include, so parse it before deciding.
        status = 0
        for line in head.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].startswith("HTTP/"):
                status = int(parts[1])
        try:
            payload = json.loads(body) if body.strip() else {}
        except json.JSONDecodeError as error:
            raise GatewayError(f"gh api {path} returned non-JSON output") from error
        return status, payload


class IssueGateway:
    """Resolve issue references against one repository."""

    def __init__(self, repository: str, client: GitHubCli | None = None) -> None:
        self.repository = repository
        self.client = client or GitHubCli(repository)

    def path_for(self, reference: IssueReference, kind: str) -> str:
        repository = reference.repository or self.repository
        return f"repos/{repository}/{kind}/{reference.number}"

    def resolve(self, reference: IssueReference) -> IssueRecord:
        repository = reference.repository or self.repository
        status, payload = self.client.request(self.path_for(reference, "issues"))
        if status == 404:
            return IssueRecord(
                number=reference.number,
                is_issue=False,
                state="missing",
                repository=reference.repository,
            )
        if status != 200:
            raise GatewayError(
                f"unexpected HTTP {status} for {repository}#{reference.number}"
            )
        # The issue endpoint also serves pull requests; ``pull_request`` is the
        # discriminator GitHub documents for that shared number space.
        is_issue = "pull_request" not in payload
        return IssueRecord(
            number=reference.number,
            is_issue=is_issue,
            state=str(payload.get("state", "unknown")),
            repository=reference.repository,
        )

    def resolve_all(self, references: list[IssueReference]) -> list[IssueRecord]:
        return [self.resolve(reference) for reference in references]


class PullRequestPolicyRunner:
    """CI entry: parse the event, resolve references, apply the gate."""

    def __init__(self, root: Path, repository: str) -> None:
        self.root = root
        self.repository = repository

    def run(self, event_path: Path, summary_path: Path | None = None) -> int:
        event = json.loads(event_path.read_text(encoding="utf-8"))
        pull_request = event["pull_request"]
        title = pull_request.get("title") or ""
        body = pull_request.get("body") or ""
        base = pull_request["base"]["ref"]
        head = pull_request["head"]["ref"]
        policy = ContributionPolicy.load(self.root)
        verdicts = {
            "branch": BranchRule(policy).evaluate(head),
            "title": SubjectRule(policy).evaluate(title),
        }
        parser = IssueReferenceParser(policy)
        references = parser.parse(body)
        gateway = IssueGateway(self.repository)
        records = gateway.resolve_all(references)
        verdicts["issues"] = PullRequestGate(policy).evaluate(
            base, body, records, head
        )
        lines = [
            f"PR #{pull_request.get('number')}: {head} -> {base}",
            f"title: {title}",
            "",
        ]
        failed = False
        for name, verdict in verdicts.items():
            status = "PASS" if verdict.accepted else "FAIL"
            lines.append(f"[{status}] {name}: {verdict.message or 'ok'}")
            failed = failed or not verdict.accepted
        if references:
            lines.append("")
            lines.append("references:")
            for reference in references:
                kind = "closing" if reference.closing else "reference"
                lines.append(
                    f"  - {reference.repository + '#' if reference.repository else '#'}"
                    f"{reference.number} ({reference.keyword}, {kind})"
                )
        report = "\n".join(lines)
        print(report)
        if summary_path is not None:
            summary_path.write_text(
                "### Contribution policy\n\n```text\n" + report + "\n```\n",
                encoding="utf-8",
            )
        payload = {
            "base": base,
            "head": head,
            "records": [asdict(record) for record in records],
            "verdicts": {
                name: {"accepted": verdict.accepted, "message": verdict.message}
                for name, verdict in verdicts.items()
            },
        }
        print(json.dumps(payload, indent=2))
        return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--summary", default="")
    args = parser.parse_args(argv)
    runner = PullRequestPolicyRunner(
        Path(__file__).resolve().parents[1], args.repository
    )
    return runner.run(
        Path(args.event), Path(args.summary) if args.summary else None
    )


if __name__ == "__main__":
    raise SystemExit(main())
