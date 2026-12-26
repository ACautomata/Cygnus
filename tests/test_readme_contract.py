"""Exercise the README contract solely through the validation CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_doc_layout import DocLayoutHarness
from tests.test_validate import FacadeHarness


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = FacadeHarness.make_root(tmp_path)
    FacadeHarness.install_validation_documents(root)
    return root


class ReadmeHarness:
    @staticmethod
    def check(root: Path, *, valid: bool = False) -> str:
        result, payload = FacadeHarness.run_json(
            root, "--scope", "full", "--check", "readme-contract"
        )
        assert result.returncode == (0 if valid else 1), result.stdout + result.stderr
        (check,) = payload["checks"]
        assert check["name"] == "readme-contract"
        assert check["status"] == ("passed" if valid else "failed")
        return check["output"]


@pytest.mark.parametrize(
    "source", ["README.md", "GLOSSARY.md", "docs/agents/document-policy.md"]
)
def test_missing_contract_sources_fail_closed(repo: Path, source: str) -> None:
    (repo / source).unlink()
    assert source in ReadmeHarness.check(repo)


def test_the_check_uses_only_checkout_sources(repo: Path) -> None:
    outside = DocLayoutHarness.write_doc(repo.parent, "outside.md", "# Other glossary")
    (repo / "GLOSSARY.md").unlink()
    (repo / "GLOSSARY.md").symlink_to(outside)
    assert "GLOSSARY.md" in ReadmeHarness.check(repo)


def test_policy_applies_to_rendered_headings_only(repo: Path) -> None:
    policy = DocLayoutHarness.read_policy_block(repo)
    policy["transient"]["heading_markers"] = ["weekly log"]
    DocLayoutHarness.write_policy_block(repo, policy)
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "# Status Report\nA weekly log.\n\n"
        "~~~bash\n# Weekly Log\n~~~\n\n"
        "## My **Weekly** Log\n\nWeekly log\n----------\n",
    )
    output = ReadmeHarness.check(repo)
    assert "README.md:8" in output and "README.md:10" in output
    assert "weekly log" in output.lower()
    assert output.count("README.md:") == 2


def test_reports_broken_links_and_images_at_each_use(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "# Cygnus\n\n[Good](GLOSSARY.md)\n[Bad](docs/broken.md)\n\n"
        "| Link | Image |\n| --- | --- |\n| [Guide][guide] | ![Logo](/logo.png) |\n"
        "\n[guide]: ./docs/guide.md\n",
    )
    output = ReadmeHarness.check(repo)
    assert "README.md:4" in output and "docs/broken.md" in output
    assert output.count("README.md:8") == 2
    assert "./docs/guide.md" in output and "/logo.png" in output


@pytest.mark.parametrize(
    ("definitions", "missing"),
    [
        ("", {"badge", "workflow", "research"}),
        ("[badge]: https://example.org/b.svg\n", {"workflow", "research"}),
        ("[workflow]: https://example.org/\n", {"badge", "research"}),
    ],
)
def test_missing_reference_definitions_are_reported_at_their_uses(
    repo: Path, definitions: str, missing: set[str]
) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "[![Validate][badge]][workflow]\n\n"
        "[`研究`][research] [说明] [现有][guide]\n"
        "\\[escaped\\]\\[text\\] and [regular brackets].\n"
        "`[literal][code]`\n\n~~~md\n[example][literal]\n~~~\n\n"
        "[guide]: GLOSSARY.md\n" + definitions,
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == len(missing)
    for label in missing:
        line = 3 if label == "research" else 1
        assert f"README.md:{line}: undefined reference [{label}]" in output


def test_fragments_resolve_in_the_target_with_github_heading_suffixes(
    repo: Path,
) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "docs/quick guide.md",
        "## 开始\n## 开始-1\n## 开始\n\n~~~md\n## Fake\n~~~\n",
    )
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "# **Quick** & `first_run`!\n"
        "[Local](#quick--first_run) [Good](docs/quick%20guide.md?plain=0#开始-2)\n"
        "[Missing](#quick-first_run)\n"
        "[Inside code](docs/quick%20guide.md#fake)\n"
        "[Wrong doc](#开始)\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 3
    assert "README.md:3" in output and "#quick-first_run" in output
    assert "README.md:4" in output and "#fake" in output
    assert "README.md:5" in output and "#开始" in output


def test_links_need_a_tracked_target_inside_this_checkout(repo: Path) -> None:
    outside = DocLayoutHarness.write_doc(repo.parent, "outside.md")
    (repo / "escape.md").symlink_to(outside)
    DocLayoutHarness.write_doc(repo, "docs/中文.md")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "[Tracked](docs/中文.md) [Directory](docs/agents/)\n"
        "[Untracked](local.md)\n[Parent](../outside.md)\n"
        "[Symlink](escape.md)\n[Deleted](docs/agents/contribution-policy.md)\n",
    )
    DocLayoutHarness.init_git_repo(repo)
    DocLayoutHarness.write_doc(repo, "local.md")
    (repo / "docs/agents/contribution-policy.md").unlink()
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 4
    for number in (2, 3, 4, 5):
        assert f"README.md:{number}" in output


def test_source_links_allow_existing_line_ranges_but_not_code_comments(
    repo: Path,
) -> None:
    DocLayoutHarness.write_doc(repo, "scripts/demo.py", "# Comment\nprint('demo')\n")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "[Valid](scripts/demo.py#L1-L2)\n"
        "[Gone](scripts/demo.py#L3)\n"
        "[Not a heading](scripts/demo.py#comment)\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 2
    assert "#L3" in output and "#comment" in output


def test_rendered_markdown_requires_an_anchor_even_for_line_like_fragments(
    repo: Path,
) -> None:
    DocLayoutHarness.write_doc(repo, "docs/README.md", '<a id="L2"></a>\nText\n')
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "[Top](#L1) [Page](docs/README.md#L1) [Directory](docs/#L1-L2)\n"
        "[Custom](docs/README.md#L2)\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:1: broken anchor") == 3
    assert "README.md:2:" not in output


def test_link_labels_are_prose_not_additional_repository_paths(repo: Path) -> None:
    script = "launch_rubric_rlcr_cygnus.sh"
    DocLayoutHarness.write_doc(repo, "scripts/" + script)
    DocLayoutHarness.write_doc(repo, "docs/path with spaces.md")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        f"[{script}](scripts/{script})\n"
        "[docs/path with spaces.md](docs/path%20with%20spaces.md)\n"
        "[RLVR](GLOSSARY.md)\n"
        f"See `missing.py` and [a script](scripts/{script}).\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 2
    assert "README.md:3:" in output and "RLVR" in output
    assert "README.md:4:" in output and "missing.py" in output


def test_missing_repository_paths_in_prose_code_and_commands(repo: Path) -> None:
    DocLayoutHarness.write_doc(repo, "cygnus/__init__.py", "")
    DocLayoutHarness.write_doc(repo, "cygnus/cli.py", "")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "Read configs/missing.yaml.\n"
        "Run `python -m cygnus.missing` or `cygnus.unknown.module`.\n\n"
        "~~~bash\nuv run python ./scripts/absent.py\n"
        "uv run python -m cygnus.cli --rollouts=examples/absent.jsonl\n~~~\n",
    )
    output = ReadmeHarness.check(repo)
    for number, path in [
        (1, "configs/missing.yaml"),
        (2, "cygnus.missing"),
        (2, "cygnus.unknown.module"),
        (5, "scripts/absent.py"),
        (6, "examples/absent.jsonl"),
    ]:
        assert any(
            f"README.md:{number}:" in line and path in line
            for line in output.splitlines()
        ), output


def test_module_commands_check_local_packages_and_ignore_external_ones(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "Run `python -m scripts.gone`.\n"
        "~~~bash\npython -m scripts.validate\n"
        "python -m pytest tests\npython -m http.server\n~~~\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.splitlines() == ["README.md:1: missing repository path scripts.gone"]


def test_config_and_example_arguments_can_refer_to_root_files(repo: Path) -> None:
    DocLayoutHarness.write_doc(repo, "cygnus/cli.py")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "~~~bash\n"
        "uv run python -m cygnus.cli --rollouts=missing.jsonl --scorer=gone.json\n"
        "python -m cygnus.cli --config missing.yaml\n"
        'python -m cygnus.cli --rollouts "$DIR/input.jsonl" --scorer=/mnt/s.json\n'
        "~~~\n生成文件 `summary.json` 与 `generations.jsonl`。\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 3
    assert "README.md:2: missing repository path missing.jsonl" in output
    assert "README.md:2: missing repository path gone.json" in output
    assert "README.md:3: missing repository path missing.yaml" in output


def test_output_paths_need_not_exist_before_running_a_command(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "~~~bash\n"
        "python scripts/validate.py --output runs/test/summary.json\n"
        'python scripts/validate.py --output="./runs/test/summary.json"\n'
        "~~~\n",
    )
    ReadmeHarness.check(repo, valid=True)


def test_literal_unicode_paths_are_distinct_from_surrounding_chinese(repo: Path) -> None:
    DocLayoutHarness.write_doc(repo, "docs/说明.md")
    DocLayoutHarness.write_doc(repo, "examples/目录/样例.json")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "参见docs/说明.md和examples/目录/样例.json中的内容。\n"
        "参见docs/不存在.md与examples/未知.json。\n"
        "也可查看 `docs/说明.md` 或用本地/远程服务。\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.splitlines() == [
        "README.md:2: missing repository path docs/不存在.md",
        "README.md:2: missing repository path examples/未知.json",
    ]


def test_literal_root_files_are_distinct_from_external_inputs(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "See `AGENTS.md` and `pyproject.toml`.\n"
        "```sh\npython missing.py --input /mnt/remote/data.jsonl\n"
        'bash "$ROOT/scripts/remote.sh"\n'
        "```\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 3
    for target in ("AGENTS.md", "pyproject.toml", "missing.py"):
        assert target in output


def test_glossary_drives_avoid_terms_without_matching_identifiers(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "GLOSSARY.md",
        "**Health check**:\n_Avoid_: `gauge`, health signal（ambiguous，see check），老说法\n"
        "**Gauge point**:\n_Avoid_: other\n",
    )
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "A Gauge point and a gauged result. [Health check](https://example.org/gauge)\n"
        "Not a **Health** signal.\n"
        "推荐写法取代老说法。\n"
        "A `GAUGE`.\n"
        '\n~~~json\n{"gauge": 1}\n~~~\n',
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 3
    assert "README.md:2" in output and "health signal" in output.lower()
    assert "README.md:3" in output and "老说法" in output
    assert "README.md:4" in output and "gauge" in output.lower()


def test_image_descriptions_are_reader_facing_glossary_text(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "![RLVR](https://example.org/diagram.svg)\n"
        '<img src="https://example.org/diagram.svg" alt="RLVR">\n'
        "![标准 GRPO](https://example.org/RLVR.svg)\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("RLVR") == 2
    assert "README.md:1:" in output and "README.md:2:" in output


def test_inline_images_separate_words_and_preserve_heading_anchors(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "# confidence ![diagram](https://example.org/image.svg) reward\n"
        "[Top](#confidence--reward)\n"
        'confidence <img src="https://example.org/image.svg" alt="RLVR"> reward\n',
    )
    assert ReadmeHarness.check(repo).splitlines() == [
        "README.md:3: GLOSSARY.md _Avoid_ term 'RLVR'",
    ]


def test_actions_badges_match_the_workflow_file_and_declared_name(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        ".github/workflows/build.yaml",
        "name: 'Build + test'\njobs:\n  build:\n    name: Wrong\n",
    )
    base = "https://github.com/example/repo/actions/workflows"
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        f"[![Build + test]({base}/build.yaml/badge.svg?branch=main)]({base}/build.yaml)\n"
        f"![Wrong]({base}/build.yaml/badge.svg)\n"
        f"![Build + test]({base}/absent.yml/badge.svg)\n"
        "![External](https://example.org/unknown.svg)\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 2
    assert "README.md:2" in output and "Wrong" in output and "Build + test" in output
    assert "README.md:3" in output and "absent.yml" in output


def test_reports_the_glossary_spelling_and_skips_urls(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "The scorer returns a result. <https://example.org/score>\n"
        "Do not call this rs-rlcr or RLVR.\n"
        "Use of confidence   reward.\n"
        "不要写我们的方法。\n",
    )
    output = ReadmeHarness.check(repo)
    assert "README.md:1" not in output
    for term in ("RS-RLCR", "RLVR", "confidence reward", "我们的方法"):
        assert term in output


def test_bare_urls_leave_adjacent_chinese_prose_visible(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "详见https://example.org/RLVR\n"
        "校准详见https://example.org/RLVR。我们的方法\n"
        "RLVR见https://example.org/page\n",
    )
    assert ReadmeHarness.check(repo).splitlines() == [
        "README.md:2: GLOSSARY.md _Avoid_ term '我们的方法'",
        "README.md:2: GLOSSARY.md _Avoid_ term '校准'",
        "README.md:3: GLOSSARY.md _Avoid_ term 'RLVR'",
    ]


def test_url_queries_are_external_in_prose_and_commands(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "详见https://example.org/?file=docs/remote.md&term=RLVR，或参见docs/local.md。\n"
        "~~~sh\ncurl https://example.org/?module=cygnus.remote\n~~~\n",
    )
    assert ReadmeHarness.check(repo).splitlines() == [
        "README.md:1: missing repository path docs/local.md",
    ]


def test_a_url_separates_words_in_a_glossary_phrase(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo, "README.md", "confidence https://example.org/RLVR reward\n"
    )
    ReadmeHarness.check(repo, valid=True)


def test_repository_references_separate_words_in_a_glossary_phrase(repo: Path) -> None:
    DocLayoutHarness.write_doc(repo, "cygnus/cli.py")
    DocLayoutHarness.write_doc(repo, "dev.yaml")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "confidence scripts/validate.py reward\n"
        "confidence `cygnus.cli` reward\n"
        "confidence `--config=dev.yaml` reward\n"
        "confidence **reward**\n",
    )
    assert ReadmeHarness.check(repo).splitlines() == [
        "README.md:4: GLOSSARY.md _Avoid_ term 'confidence reward'",
    ]


def test_exact_canonical_spelling_retains_precedence_over_conflicting_aliases(
    repo: Path,
) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "Bimodal Reward and Brier score.\nA bimodal reward.\nCompare RLVR/GRPO.\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 2
    assert "README.md:2" in output and "bimodal reward" in output
    assert "README.md:3" in output and "RLVR" in output


def test_wrapping_does_not_hide_forbidden_phrases_or_create_new_ones(
    repo: Path,
) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "The Brier\nscore is an evaluation metric.\n\n"
        "A confidence\nreward.\n\n"
        "## Status   Report\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 2
    assert "README.md:4" in output and "confidence reward" in output
    assert "README.md:7" in output and "status report" in output


def test_bad_targets_are_reported_together_without_losing_cli_json(repo: Path) -> None:
    DocLayoutHarness.write_doc(repo, ".github/workflows/broken.yml", "name: [bad\n")
    DocLayoutHarness.write_doc(repo, ".github/workflows/unnamed.yml", "jobs: {}\n")
    DocLayoutHarness.write_doc(repo, "docs/README.md", "## Guide\n")
    (repo / "binary").write_bytes(b"\xff")
    base = "https://github.com/example/repo/actions/workflows"
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        f"![Build]({base}/broken.yml/badge.svg)\n"
        f"![Other]({base}/unnamed.yml/badge.svg)\n"
        "[Directory](docs/#guide)\n"
        "[Missing](docs/#other)\n"
        "[Binary](binary#section)\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 4
    for target in ("broken.yml", "unnamed.yml", "docs/#other", "binary#section"):
        assert target in output


def test_valid_readme_uses_real_commands_and_canonical_terms(repo: Path) -> None:
    for filename in (
        "cygnus/cli.py",
        "examples/audit/t4-det-baseline.json",
        "configs/dev.yaml",
    ):
        DocLayoutHarness.write_doc(repo, filename, "")
    DocLayoutHarness.write_doc(repo, ".github/workflows/check.yml", "name: Validate\n")
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        "# Cygnus\n\n"
        "![Validate](https://github.com/a/b/actions/workflows/check.yml/badge.svg)\n"
        "[词表](GLOSSARY.md#方法) · [方法](#方法) · [网页](https://example.org/no.md)\n\n"
        "## 方法\n数值校准、校准能力、rubric 条件化的内生自评和 Brier score。\n"
        "The scorer returns `brier_score`. See `examples/audit/t4-det-baseline.json`.\n\n"
        "```sh\nuv run python -m cygnus.cli\n"
        "uv run python scripts/validate.py --scope ticket\n"
        'cat configs/dev.yaml /mnt/output/health.json "$RUN_DIR/health.json"\n'
        "```\n",
    )
    DocLayoutHarness.init_git_repo(repo)
    ReadmeHarness.check(repo, valid=True)


def test_html_navigation_and_badges_share_the_markdown_contract(repo: Path) -> None:
    DocLayoutHarness.write_doc(
        repo,
        "README.md",
        '<h1 align="center">Cygnus</h1>\n'
        '<p align="center">\n'
        '<a href="missing.md">Missing</a>\n'
        '<img alt="Test" src="https://github.com/a/b/actions/workflows/gone.yml/badge.svg">\n'
        "</p>\n\n"
        '<a name="custom"></a> [Start](#custom) [Top](#cygnus)\n'
        'See <a href="#missing">more</a>.\n\n'
        "<h2>Status Report</h2>\n"
        "<!-- [Missing](invisible.md) -->\n",
    )
    output = ReadmeHarness.check(repo)
    assert output.count("README.md:") == 4
    for number, target in [
        (3, "missing.md"),
        (4, "gone.yml"),
        (8, "#missing"),
        (10, "status report"),
    ]:
        assert any(
            f"README.md:{number}:" in line and target in line.lower()
            for line in output.splitlines()
        ), output
