"""Check the root README against the local checkout and its document policy.

Markdown links, images, and headings are parsed as markup. Literal repository
paths are checked in both prose and code examples. The glossary applies to
reader-facing prose, including inline terms, but not to command transcripts.
For a GitHub Actions badge, its alt text names the workflow in the linked YAML.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from posixpath import normpath
from unicodedata import category
from urllib.parse import unquote, urlsplit

import yaml
from markdown_it import MarkdownIt

from check_support import CheckOutcome, FileWalk, GitFiles
from doc_layout import POLICY_PATH, SKIPPED_DIRS, DocumentPolicy, PolicyError


class RepositoryTree:
    """Files in the Git index that are also available in this checkout."""

    def __init__(self, root: Path) -> None:
        self.root = root
        # NUL delimiters preserve UTF-8 filenames regardless of core.quotePath.
        if (root / ".git").exists():
            git = GitFiles.run(root, "ls-files", "-z")
            if git.returncode:
                raise OSError(git.stderr.strip())
            names = git.stdout.rstrip("\0").split("\0")
        else:
            names = FileWalk.files(root, SKIPPED_DIRS)
        self.files = {Path(name) for name in names if name}
        self.directories = {parent for path in self.files for parent in path.parents}
        self.roots = {path.name for path in self.directories if len(path.parts) == 1}

    def find(self, name: str) -> Path | None:
        relative = Path(normpath(name))
        if relative not in self.files and relative not in self.directories:
            return None
        path = self.root / relative
        try:
            if not path.resolve(strict=True).is_relative_to(self.root):
                return None
            if relative in self.files:
                return path if path.is_file() and not name.endswith("/") else None
            return path if path.is_dir() else None
        except (OSError, RuntimeError):
            return None

    # Ignore absolute paths, URLs and paths relative to shell variables.
    references = re.compile(
        r"(?<![\w./$~-])(?:"
        r"(?P<module>cygnus(?:\.[a-zA-Z_]\w*)+)"
        r"|(?P<path>(?:[.\w-]+/)+[.\w-]*|[\w.-]+\.(?:py|sh|md|toml|lock)\b)"
        r")",
        re.ASCII,
    )

    def is_path(self, path: str) -> bool:
        return (
            path.startswith("./")
            or path.partition("/")[0] in self.roots
            or Path(path).suffix
            in {
                ".py",
                ".sh",
                ".md",
                ".toml",
                ".lock",
                ".yaml",
                ".yml",
                ".json",
                ".jsonl",
            }
        )

    def mask_reference(self, match: re.Match[str]) -> str:
        return (
            " "
            if match["module"] or self.is_path(match["path"].rstrip("."))
            else match[0]
        )

    def missing_references(self, text: str) -> Iterator[str]:
        for match in self.references.finditer(text):
            if module := match["module"]:
                stem = module.replace(".", "/")
                if not (self.find(stem + ".py") or self.find(stem + "/__init__.py")):
                    yield module
                continue
            path = match["path"].rstrip(".")
            if self.is_path(path) and self.find(path) is None:
                yield path


class Glossary:
    """Match whole English words and Chinese phrases, preferring full headwords."""

    def __init__(self, source: str) -> None:
        self.avoid: dict[str, str] = {}
        for entry in re.findall(r"^\s*_Avoid_\s*[:：](.+)$", source, re.MULTILINE):
            terms = re.sub(r"[（(][^）)]*[）)]", "", entry)
            for item in re.split(r"[,，、;；]", terms):
                if term := item.strip(" `\t"):
                    self.avoid[term.casefold()] = term
        self.canonical: set[str] = set()
        for heading in re.findall(r"^\*\*(.+?)\*\*[:：]", source, re.MULTILINE):
            self.canonical.update(
                part.strip() for part in re.split(r"[()（）]", heading)
            )
        canonical = {term.casefold() for term in self.canonical}
        # A headword can itself contain a shorter alias, e.g. 数值校准 vs 校准.
        terms = sorted(
            (self.avoid.keys() | canonical) - {""}, key=lambda t: (-len(t), t)
        )
        patterns = []
        for term in terms:
            start = r"(?<![a-z0-9_])" if term[0].isascii() else ""
            end = r"(?![a-z0-9_])" if term[-1].isascii() else ""
            patterns.append(start + r"\s+".join(map(re.escape, term.split())) + end)
        self.words = re.compile("|".join(patterns), re.IGNORECASE)

    def violations(self, start: int, text: str) -> Iterator[tuple[int, str]]:
        prose = re.sub(r"\b[\w+.-]+://\S+", " ", text)
        for match in self.words.finditer(prose):
            spelling = " ".join(match[0].split())
            term = self.avoid.get(spelling.casefold())
            if term and spelling not in self.canonical:
                yield start + prose.count("\n", 0, match.start()), term


@dataclass(frozen=True)
class Link:
    line: int
    destination: str
    alt: str | None = None


class HtmlFragment(HTMLParser):
    """Include native HTML used for navigation and centered headings or badges."""

    def __init__(self, document: MarkdownDocument, start: int) -> None:
        super().__init__()
        self.document = document
        self.start = start
        self.heading_line = 0
        self.heading: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        line = self.start + self.getpos()[0] - 1
        values = {key: value or "" for key, value in attrs}
        if anchor := values.get("id") or (tag == "a" and values.get("name")):
            self.document.custom_anchors.add(anchor)
        if tag == "a" and "href" in values:
            self.document.links.append(Link(line, values["href"]))
        if tag == "img" and "src" in values:
            self.document.links.append(Link(line, values["src"], values.get("alt", "")))
        if re.fullmatch("h[1-6]", tag):
            self.heading_line = line
            self.heading.clear()

    def handle_data(self, data: str) -> None:
        if self.heading_line:
            self.heading.append(data)
        line = self.start + self.getpos()[0] - 1
        self.document.prose.append((line, data))

    def handle_endtag(self, tag: str) -> None:
        if self.heading_line and re.fullmatch("h[1-6]", tag):
            self.document.headings.append((self.heading_line, "".join(self.heading)))
            self.heading_line = 0


class MarkdownDocument:
    """Collect rendered text and its original source lines."""

    def __init__(self, source: str) -> None:
        self.headings: list[tuple[int, str]] = []
        self.custom_anchors: set[str] = set()
        self.links: list[Link] = []
        self.code: list[tuple[int, str]] = []
        self.prose: list[tuple[int, str]] = []
        tokens = MarkdownIt().enable(["table", "strikethrough"]).parse(source)
        for index, block in enumerate(tokens):
            if not block.map:
                continue
            line = block.map[0] + 1
            if block.type == "html_block":
                HtmlFragment(self, line).feed(block.content)
            if block.type in ("fence", "code_block"):
                self.code.append((line + (block.type == "fence"), block.content))
            if block.type != "inline":
                continue
            text = []
            for child in block.children or []:
                if child.type in ("text", "code_inline"):
                    text.append(child.content)
                elif child.type == "html_inline":
                    HtmlFragment(self, line).feed(child.content)
                elif child.type == "link_open":
                    self.links.append(Link(line, child.attrs["href"]))
                elif child.type == "image":
                    self.links.append(Link(line, child.attrs["src"], child.content))
                elif child.type in ("softbreak", "hardbreak"):
                    text.append("\n")
                    line += 1
            rendered = "".join(text)
            start = block.map[0] + 1
            self.prose.append((start, rendered))
            if tokens[index - 1].type == "heading_open":
                self.headings.append((start, rendered))

    def anchors(self) -> set[str]:
        """Keep hyphens and underscores and replace each space with a hyphen."""
        seen = set()
        for _, heading in self.headings:
            base = "".join(
                c
                for c in heading.strip().lower()
                if c in " -" or category(c)[0] in "LMN" or category(c) == "Pc"
            ).replace(" ", "-")
            anchor, suffix = base, 0
            while anchor in seen:
                suffix += 1
                anchor = f"{base}-{suffix}"
            seen.add(anchor)
        return seen | self.custom_anchors


class LinkTargets:
    def __init__(self, tree: RepositoryTree, readme: MarkdownDocument) -> None:
        self.tree = tree
        self.anchors = {tree.root / "README.md": readme.anchors()}

    def violation(self, link: Link) -> str | None:
        url = urlsplit(link.destination)
        if url.hostname == "github.com":
            badge = re.fullmatch(
                r"/[^/]+/[^/]+/actions/workflows/([^/]+)/badge\.svg",
                unquote(url.path),
            )
            if badge:
                return self.badge_violation(badge[1], link.alt)
        if url.scheme or url.netloc:
            return None
        path = self.tree.find(
            unquote(url.path).lstrip("/") if url.path else "README.md"
        )
        if path is None:
            return f"broken link {link.destination}"
        if url.fragment and not self.has_anchor(path, unquote(url.fragment)):
            return f"broken anchor {unquote(link.destination)}"
        return None

    def has_anchor(self, path: Path, fragment: str) -> bool:
        if path.is_dir():
            relative = path.relative_to(self.tree.root) / "README.md"
            path = self.tree.find(relative.as_posix())
            if path is None:
                return False
        if lines := re.fullmatch(r"L(\d+)(?:-L(\d+))?", fragment):
            start, end = int(lines[1]), int(lines[2] or lines[1])
            return 1 <= start <= end <= len(path.read_bytes().splitlines())
        if path.suffix.lower() not in {".md", ".markdown", ".html", ".svg"}:
            return False
        if path not in self.anchors:
            source = path.read_text(encoding="utf-8")
            self.anchors[path] = MarkdownDocument(source).anchors()
        return fragment in self.anchors[path]

    def badge_violation(self, filename: str, alt: str | None) -> str | None:
        path = self.tree.find(f".github/workflows/{filename}")
        if not path or path.suffix not in (".yaml", ".yml"):
            return f"unknown workflow {filename}"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        name = config.get("name") if isinstance(config, dict) else None
        if not isinstance(name, str) or not name:
            return f"workflow {filename} has no name"
        if alt is not None and alt != name:
            return f"badge {alt!r} must match workflow {filename} name {name!r}"
        return None


class ReadmeContractCheck:
    name = "readme-contract"

    @classmethod
    def check(cls, root: Path) -> CheckOutcome:
        try:
            tree = RepositoryTree(root)
            for source in ("README.md", "GLOSSARY.md", POLICY_PATH):
                if not (root / source).resolve().is_relative_to(root):
                    raise OSError(f"{source} resolves outside the checkout")
            readme = (root / "README.md").read_text(encoding="utf-8")
            glossary = Glossary((root / "GLOSSARY.md").read_text(encoding="utf-8"))
            policy = DocumentPolicy.load(root)
            if policy is None:
                raise PolicyError(f"missing {POLICY_PATH}")
        except (OSError, RuntimeError, UnicodeError, PolicyError) as error:
            return CheckOutcome(
                cls.name, "failed", reason=str(error), output=str(error)
            )

        document = MarkdownDocument(readme)
        issues: list[tuple[int, str]] = []
        for start, block in document.code + document.prose:
            for line, text in enumerate(block.splitlines(), start):
                for reference in tree.missing_references(text):
                    issues.append((line, f"missing repository path {reference}"))
        for start, text in document.prose:
            # Literal filenames can contain an alias without using it as prose.
            prose = tree.references.sub(tree.mask_reference, text)
            for line, term in glossary.violations(start, prose):
                issues.append((line, f"GLOSSARY.md _Avoid_ term {term!r}"))
        targets = LinkTargets(tree, document)
        for link in document.links:
            try:
                violation = targets.violation(link)
            except (OSError, ValueError, yaml.YAMLError) as error:
                violation = f"cannot verify {link.destination}: {error}"
            if violation:
                issues.append((link.line, violation))
        for line, heading in document.headings:
            title = " ".join(heading.casefold().split())
            for marker in policy["transient"]["heading_markers"]:
                if marker.casefold() in title:
                    issues.append((line, f"transient heading {marker!r}"))
        if issues:
            return CheckOutcome(
                cls.name,
                "failed",
                reason=f"{len(issues)} README violation(s)",
                output="\n".join(
                    f"README.md:{line}: {detail}" for line, detail in sorted(issues)
                ),
            )
        return CheckOutcome(cls.name, "passed")
