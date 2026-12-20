"""Single rule engine for the repository contribution policy.

``docs/agents/contribution-policy.md`` carries a fenced
``json contribution-policy`` block.  The local Git hooks, the shared
validation facade, and the pull-request workflow all evaluate the same rules
through this module, so a rule changes in exactly one place.

Nothing here talks to the network.  Issue metadata reaches :class:`PullRequestGate`
as an injected :class:`IssueRecord` sequence, which lets the GitHub lookup stay
in the adapter layer and keeps every decision offline-testable.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from check_support import CheckOutcome, FencedBlock

POLICY_PATH = "docs/agents/contribution-policy.md"
POLICY_FENCE = "json contribution-policy"
CODE_SPAN = re.compile(r"`[^`\n]*`")
ISSUE_REFERENCE = re.compile(
    r"\b(?P<keyword>closes|close|closed|fixes|fix|fixed|resolves|resolve|resolved"
    r"|refs|references|part of)"
    r"\s*:?[ \t]+(?P<targets>(?:(?:[\w.-]+/[\w.-]+)?#\d+[ \t,]*(?:and[ \t]+)?)+)",
    re.IGNORECASE,
)
ISSUE_TARGET = re.compile(r"(?:(?P<repo>[\w.-]+/[\w.-]+))?#(?P<number>\d+)")
RELEASE_PREFIX = re.compile(r"^release/(?P<issue>\d+)-")


class PolicyError(Exception):
    """The policy document is missing a required field or is malformed."""


@dataclass(frozen=True)
class Verdict:
    """One accept/reject decision with an actionable reason."""

    accepted: bool
    message: str = ""

    @staticmethod
    def ok() -> "Verdict":
        return Verdict(True)

    @staticmethod
    def reject(message: str) -> "Verdict":
        return Verdict(False, message)


@dataclass(frozen=True)
class IssueRecord:
    """Resolved metadata for one referenced GitHub number."""

    number: int
    is_issue: bool
    state: str = "open"
    repository: str = ""


@dataclass(frozen=True)
class IssueReference:
    """One keyword-qualified issue reference found in a pull-request body."""

    keyword: str
    number: int
    repository: str = ""
    closing: bool = False


@dataclass(frozen=True)
class ReferenceResolution:
    """A reference paired with the metadata the gateway returned for it."""

    reference: IssueReference
    record: IssueRecord | None


@dataclass(frozen=True)
class PullRequest:
    """The pull-request fields the policy depends on."""

    title: str
    body: str
    base_branch: str
    head_branch: str


class ContributionPolicy:
    """Load the machine-readable policy and expose its compiled rules."""

    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.types = tuple(self._strings("commit", "types"))
        self.merge_prefixes = tuple(
            self._strings("commit", "merge_subject_prefixes")
        )
        self.permanent = tuple(self._strings("branches", "permanent"))
        self.prefixes = tuple(self._strings("branches", "prefixes"))
        self.coordinator_patterns = tuple(
            re.compile(item)
            for item in self._section("branches").get("coordinator_patterns", [])
        )
        self.grandfathered_patterns = tuple(
            re.compile(item)
            for item in self._strings("branches", "grandfathered_patterns")
        )
        self.slug_pattern = re.compile(self._string("branches", "slug_pattern"))
        self.branch_examples = tuple(self._strings("branches", "examples"))
        self.commit_examples = tuple(self._strings("commit", "examples"))
        self.closing_keywords = frozenset(
            self._strings("pull_request", "closing_keywords")
        )
        self.reference_keywords = frozenset(
            self._strings("pull_request", "reference_keywords")
        )
        self.main_head_prefixes = tuple(
            self._strings("pull_request", "main_head_prefixes")
        )
        self.develop_head_prefixes = tuple(
            self._strings("pull_request", "develop_head_prefixes")
        )
        escaped = "|".join(re.escape(item) for item in self.types)
        self.subject_pattern = re.compile(
            rf"^(?:{escaped})(?:\([a-z0-9][a-z0-9._/-]*\))?!?: \S"
        )

    def _section(self, name: str) -> dict:
        section = self.raw.get(name)
        if not isinstance(section, dict):
            raise PolicyError(f"policy section {name!r} must be an object")
        return section

    def _string(self, section: str, key: str) -> str:
        value = self._section(section).get(key)
        if not isinstance(value, str) or not value:
            raise PolicyError(f"policy field {section}.{key} must be a string")
        return value

    def _strings(self, section: str, key: str) -> list[str]:
        value = self._section(section).get(key)
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item for item in value)
        ):
            raise PolicyError(
                f"policy field {section}.{key} must be a non-empty string list"
            )
        return value

    @classmethod
    def load(cls, root: Path) -> "ContributionPolicy":
        path = root / POLICY_PATH
        if not path.is_file():
            raise PolicyError(f"policy document {POLICY_PATH} is missing")
        block = FencedBlock.extract(
            path.read_text(encoding="utf-8"),
            POLICY_FENCE,
            error_type=PolicyError,
            label="contribution policy block",
        )
        try:
            raw = json.loads(block)
        except json.JSONDecodeError as error:
            raise PolicyError(f"policy block is not valid JSON: {error}") from error
        if not isinstance(raw, dict):
            raise PolicyError("policy block must be a JSON object")
        return cls(raw)

    def describe_subject(self) -> str:
        return (
            "expected '<type>(<scope>): <description>' with type in "
            f"{', '.join(self.types)}; scope optional. "
            f"Example: {self.commit_examples[0]}"
        )

    def describe_branch(self) -> str:
        prefixes = ", ".join(f"{item}/<issue>-<slug>" for item in self.prefixes)
        return (
            f"expected {prefixes}, ticket/<n>, integration/<spec>, or a "
            f"grandfathered legacy name. Example: {self.branch_examples[0]}"
        )


class SubjectRule:
    """Conventional Commits subjects for commits and pull-request titles."""

    def __init__(self, policy: ContributionPolicy) -> None:
        self.policy = policy

    def evaluate(self, subject: str) -> Verdict:
        text = subject.strip()
        if not text:
            return Verdict.reject("empty subject; " + self.policy.describe_subject())
        if any(text.startswith(item) for item in self.policy.merge_prefixes):
            return Verdict.ok()
        if not self.policy.subject_pattern.match(text):
            return Verdict.reject(
                f"invalid subject {subject!r}: " + self.policy.describe_subject()
            )
        return Verdict.ok()


class BranchRule:
    """Git Flow branch names plus coordinator and grandfathered patterns."""

    def __init__(self, policy: ContributionPolicy) -> None:
        self.policy = policy

    def evaluate(self, branch: str) -> Verdict:
        name = branch.strip()
        if not name or name == "HEAD":
            return Verdict.reject(
                "detached HEAD has no branch name; push from a named branch. "
                + self.policy.describe_branch()
            )
        if name in self.policy.permanent:
            return Verdict.ok()
        if any(item.match(name) for item in self.policy.coordinator_patterns):
            return Verdict.ok()
        if any(item.match(name) for item in self.policy.grandfathered_patterns):
            return Verdict.ok()
        prefix, separator, slug = name.partition("/")
        if not separator or prefix not in self.policy.prefixes:
            return Verdict.reject(
                f"branch {branch!r} is outside the Git Flow model: "
                + self.policy.describe_branch()
            )
        candidate = slug
        issue, dash, remainder = slug.partition("-")
        if dash and issue.isdigit():
            candidate = remainder
        if not candidate or not self.policy.slug_pattern.match(candidate):
            return Verdict.reject(
                f"branch {branch!r} has an invalid slug {slug!r}: use lowercase "
                "letters, digits and single - or _ separators, optionally "
                "prefixed with the issue number. " + self.policy.describe_branch()
            )
        return Verdict.ok()


class IssueReferenceParser:
    """Extract keyword-qualified issue references from pull-request prose."""

    def __init__(self, policy: ContributionPolicy) -> None:
        self.policy = policy

    @staticmethod
    def _prose_lines(body: str) -> list[str]:
        lines: list[str] = []
        fenced = False
        for line in body.splitlines():
            if line.lstrip().startswith("```"):
                fenced = not fenced
                continue
            if not fenced:
                lines.append(CODE_SPAN.sub("", line))
        return lines

    def parse(self, body: str) -> list[IssueReference]:
        found: dict[tuple[int, str, bool], IssueReference] = {}
        for line in self._prose_lines(body):
            for match in ISSUE_REFERENCE.finditer(line):
                keyword = match.group("keyword").lower()
                closing = keyword in self.policy.closing_keywords
                for target in ISSUE_TARGET.finditer(match.group("targets")):
                    repository = target.group("repo") or ""
                    number = int(target.group("number"))
                    key = (number, repository, closing)
                    found.setdefault(
                        key,
                        IssueReference(
                            keyword=keyword,
                            number=number,
                            repository=repository,
                            closing=closing,
                        ),
                    )
        return sorted(
            found.values(), key=lambda item: (item.number, item.repository)
        )


class PullRequestGate:
    """Decide whether a pull request satisfies the issue-linking policy."""

    def __init__(self, policy: ContributionPolicy) -> None:
        self.policy = policy
        self.parser = IssueReferenceParser(policy)

    @staticmethod
    def _link(number: int, repository: str) -> str:
        return f"{repository}#{number}" if repository else f"#{number}"

    def check_head(self, base_branch: str, head_branch: str) -> Verdict:
        """Git Flow restricts which branches may target main and develop."""
        if not head_branch:
            return Verdict.ok()
        prefix = head_branch.partition("/")[0]
        if base_branch == "main" and prefix not in self.policy.main_head_prefixes:
            allowed = ", ".join(f"{item}/*" for item in self.policy.main_head_prefixes)
            return Verdict.reject(
                f"only {allowed} may target main, but the head branch is "
                f"{head_branch!r}. Features target develop; main takes releases "
                "and hotfixes"
            )
        if (
            base_branch == "develop"
            and prefix not in self.policy.develop_head_prefixes
        ):
            allowed = ", ".join(
                f"{item}/*" for item in self.policy.develop_head_prefixes
            )
            return Verdict.reject(
                f"only {allowed} may target develop, but the head branch is "
                f"{head_branch!r}"
            )
        return Verdict.ok()

    def evaluate(
        self,
        base_branch: str,
        body: str,
        records: list[IssueRecord],
        head_branch: str = "",
    ) -> Verdict:
        source = self.check_head(base_branch, head_branch)
        if not source.accepted:
            return source
        references = self.parser.parse(body)
        if not references:
            return Verdict.reject(
                "no issue reference found. Add 'Closes #N' when the ticket is "
                "complete, or 'Refs #N' / 'Part of #N' for partial work. A bare "
                "'#N' without a keyword does not count."
            )
        index = {
            (record.number, record.repository): record for record in records
        }
        resolved = [
            ReferenceResolution(
                reference,
                index.get((reference.number, reference.repository)),
            )
            for reference in references
        ]
        problems: list[str] = []
        issues: list[ReferenceResolution] = []
        for item in resolved:
            label = self._link(item.reference.number, item.reference.repository)
            if item.record is None or item.record.state == "missing":
                problems.append(
                    f"{label}: no such issue in this repository (it may not "
                    "exist yet; create it first)"
                )
            elif not item.record.is_issue:
                problems.append(
                    f"{label}: that number is a pull request, not an issue"
                )
            else:
                issues.append(item)
        if problems:
            return Verdict.reject("; ".join(problems))
        if not issues:
            return Verdict.reject("no resolvable issue reference")
        if base_branch in ("main", "develop"):
            if not any(item.reference.closing for item in issues) and not any(
                item.reference.keyword == "part of" for item in issues
            ):
                return Verdict.reject(
                    f"a pull request targeting {base_branch} must complete a "
                    "ticket ('Closes #N') or explicitly continue one "
                    "('Part of #N'); 'Refs #N' alone is not enough"
                )
        release = RELEASE_PREFIX.match(base_branch)
        if release:
            own = int(release.group("issue"))
            closed = [
                self._link(item.reference.number, item.reference.repository)
                for item in issues
                if item.reference.closing
                and item.reference.number == own
                and not item.reference.repository
            ]
            if closed:
                return Verdict.reject(
                    f"{', '.join(closed)} would close the experiment ticket that "
                    f"{base_branch} still has to validate. Use 'Refs #{own}' or "
                    f"'Part of #{own}' until the experiment evidence is accepted"
                )
        return Verdict.ok()


class ContributionPolicyCheck:
    """Repository-side consistency check behind the validation facade."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def run(self) -> CheckOutcome:
        name = "contribution-policy"
        command = [
            sys.executable,
            "scripts/contribution_policy.py",
            "--self-check",
        ]
        try:
            policy = ContributionPolicy.load(self.root)
            failures = self.verify(policy)
        except PolicyError as error:
            return CheckOutcome(
                name,
                "failed",
                reason=str(error),
                command=command,
                returncode=1,
                output=str(error),
            )
        if failures:
            return CheckOutcome(
                name,
                "failed",
                command=command,
                returncode=1,
                output="\n".join(failures),
            )
        return CheckOutcome(
            name,
            "passed",
            command=command,
            returncode=0,
            output=(
                "policy parsed; documented commit and branch examples are valid"
            ),
        )

    @staticmethod
    def verify(policy: ContributionPolicy) -> list[str]:
        """The policy's own examples must satisfy its own rules."""
        failures: list[str] = []
        subject = SubjectRule(policy)
        branch = BranchRule(policy)
        for example in policy.commit_examples:
            verdict = subject.evaluate(example)
            if not verdict.accepted:
                failures.append(f"documented commit example rejected: {verdict.message}")
        for example in policy.branch_examples:
            verdict = branch.evaluate(example)
            if not verdict.accepted:
                failures.append(f"documented branch example rejected: {verdict.message}")
        for permanent in policy.permanent:
            verdict = branch.evaluate(permanent)
            if not verdict.accepted:
                failures.append(
                    f"permanent branch {permanent!r} rejected: {verdict.message}"
                )
        parser = IssueReferenceParser(policy)
        for keyword in sorted(policy.closing_keywords | policy.reference_keywords):
            references = parser.parse(f"{keyword} #174")
            if not references:
                failures.append(f"keyword {keyword!r} yields no issue reference")
            elif references[0].closing != (
                keyword in policy.closing_keywords
            ):
                failures.append(f"keyword {keyword!r} has the wrong closing flag")
        return failures


class ContributionPolicyCli:
    """Command-line surface shared by the hooks, CI, and maintainers."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def run(self, argv: list[str] | None = None) -> int:
        args = self.parse_args(argv)
        try:
            policy = ContributionPolicy.load(self.root)
        except PolicyError as error:
            print(f"contribution-policy: {error}", file=sys.stderr)
            return 1
        if args.command == "self-check":
            failures = ContributionPolicyCheck.verify(policy)
            for failure in failures:
                print(failure, file=sys.stderr)
            return 1 if failures else 0
        if args.command == "subject":
            return self.report(SubjectRule(policy).evaluate(args.subject))
        if args.command == "branch":
            return self.report(BranchRule(policy).evaluate(args.branch))
        if args.command == "references":
            references = IssueReferenceParser(policy).parse(args.body)
            print(
                json.dumps(
                    [
                        {
                            "number": item.number,
                            "repository": item.repository,
                            "keyword": item.keyword,
                            "closing": item.closing,
                        }
                        for item in references
                    ],
                    indent=2,
                )
            )
            return 0
        if args.command == "pull-request":
            return self.pull_request(policy, args)
        print(f"unknown command {args.command!r}", file=sys.stderr)
        return 2

    @staticmethod
    def report(verdict: Verdict) -> int:
        if not verdict.accepted:
            print(f"contribution-policy: {verdict.message}", file=sys.stderr)
        return 0 if verdict.accepted else 1

    def pull_request(self, policy: ContributionPolicy, args: argparse.Namespace) -> int:
        verdict = SubjectRule(policy).evaluate(args.title)
        if not verdict.accepted:
            self.report(Verdict.reject(f"pull-request title: {verdict.message}"))
            return 1
        body = Path(args.body_file).read_text(encoding="utf-8") if args.body_file else args.body
        records: list[IssueRecord] = []
        if args.records:
            raw = json.loads(Path(args.records).read_text(encoding="utf-8"))
            records = [IssueRecord(**item) for item in raw]
        return self.report(
            PullRequestGate(policy).evaluate(args.base, body, records)
        )

    @staticmethod
    def parse_args(argv: list[str] | None) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument(
            "command",
            choices=("self-check", "subject", "branch", "references", "pull-request"),
        )
        parser.add_argument("--subject", default="")
        parser.add_argument("--branch", default="")
        parser.add_argument("--title", default="")
        parser.add_argument("--body", default="")
        parser.add_argument("--body-file", default="")
        parser.add_argument("--base", default="main")
        parser.add_argument("--records", default="")
        return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return ContributionPolicyCli(Path(__file__).resolve().parents[1]).run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
