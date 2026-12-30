from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from subprocess import CompletedProcess
from types import ModuleType
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_PATH = ROOT / ".github" / "scripts" / "bootstrap_repo.py"


class ModuleLoader:
    def load(self, name: str, path: Path) -> ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


bootstrap_repo = ModuleLoader().load("bootstrap_repo_under_test", BOOTSTRAP_PATH)


class BootstrapRepoTest(unittest.TestCase):
    def make_bootstrapper(self, *, dry_run: bool = False) -> object:
        with mock.patch.object(bootstrap_repo.Bootstrapper, "load_state", return_value={}):
            return bootstrap_repo.Bootstrapper(auto=True, dry_run=dry_run)

    def test_bootstrap_exposes_only_label_and_plugin_steps(self) -> None:
        for removed in (
            "step_hooks",
            "step_auto_mode",
            "step_template_cleanup",
            "step_develop",
            "step_repo_settings",
            "step_rulesets",
            "step_secrets",
            "enable_hooks",
            "enable_auto_mode",
        ):
            self.assertFalse(hasattr(bootstrap_repo.Bootstrapper, removed), removed)
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(io.StringIO()):
            bootstrap_repo.main(["--hooks-only"])
        self.assertEqual(2, ctx.exception.code)

    def test_step_labels_creates_only_triage_and_review_labels(self) -> None:
        created: list[str] = []

        def fake_gh(*args: str, env: object = None, input_text: str | None = None) -> CompletedProcess[str]:
            if args[:2] == ("label", "list"):
                return CompletedProcess(args, 0, "[]", "")
            if args[:2] == ("label", "create"):
                created.append(args[2])
            return CompletedProcess(args, 0, "", "")

        b = self.make_bootstrapper()
        b.gh = fake_gh  # type: ignore[method-assign]
        b.step_labels()
        self.assertEqual(6, len(created))
        self.assertTrue({"needs-triage", "ready-for-agent", "claude-review:auto"} <= set(created))
        self.assertNotIn("review:rethink", created)
        self.assertNotIn("pr-agent:clean", created)
        self.assertTrue(b.done.get("labels"))

    def test_admin_token_used_for_labels_and_no_secret_or_ruleset_writes(self) -> None:
        token_env = {"GH_TOKEN": "tok123", "GITHUB_TOKEN": "tok123"}
        gh_calls: list[tuple[tuple[str, ...], dict[str, str] | None]] = []

        def fake_gh(*args: str, env: dict[str, str] | None = None, input_text: str | None = None) -> CompletedProcess[str]:
            gh_calls.append((args, env))
            if args[:2] == ("label", "list"):
                return CompletedProcess(args, 0, "[]", "")
            return CompletedProcess(args, 0, "", "")

        with (
            mock.patch.dict(os.environ, {"GH_ADMIN_TOKEN": "tok123", "ANTHROPIC_API_KEY": "sk-test"}, clear=False),
            mock.patch.object(bootstrap_repo, "ENV_FILE", Path("/nonexistent/.env")),
        ):
            b = self.make_bootstrapper()
            b.gh = fake_gh  # type: ignore[method-assign]
            b.step_labels()

        self.assertTrue(gh_calls)
        for args, env in gh_calls:
            self.assertEqual(token_env, env, f"call {args} did not use admin_env")
            self.assertNotEqual(args[0], "secret")
            self.assertNotEqual(args[0], "api")

    def test_dry_run_previews_without_writing_labels_plugins_or_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "state.json"
            commands: list[list[str]] = []

            def fake_run_cmd(cmd: list[str], **kwargs: object) -> CompletedProcess[str]:
                commands.append(cmd)
                if cmd[:3] == ["gh", "label", "list"]:
                    return CompletedProcess(cmd, 0, "[]", "")
                if cmd[:3] == ["claude", "plugin", "list"]:
                    return CompletedProcess(cmd, 0, json.dumps([]), "")
                return CompletedProcess(cmd, 0, "", "")

            with (
                mock.patch.object(bootstrap_repo.Bootstrapper, "state_path", return_value=state_file),
                mock.patch.object(bootstrap_repo.Bootstrapper, "run_cmd", side_effect=fake_run_cmd),
                redirect_stderr(io.StringIO()),
                mock.patch("builtins.print"),
            ):
                b = bootstrap_repo.Bootstrapper(auto=True, dry_run=True)
                rc = b.execute()

            self.assertEqual(0, rc)
            self.assertFalse(state_file.exists())
            for cmd in commands:
                self.assertNotIn("create", cmd)
                self.assertNotIn("install", cmd)
                self.assertNotIn("secret", cmd)

    def test_execute_calls_labels_and_plugins_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "cygnus-bootstrap-state.json"
            b = self.make_bootstrapper()
            with (
                mock.patch.object(bootstrap_repo.Bootstrapper, "state_path", return_value=state_file),
                mock.patch.object(bootstrap_repo.Bootstrapper, "step_labels") as labels,
                mock.patch.object(bootstrap_repo.Bootstrapper, "step_plugins") as plugins,
                mock.patch("builtins.print"),
            ):
                self.assertEqual(0, b.execute())
            self.assertTrue(state_file.is_file())
            self.assertEqual({}, json.loads(state_file.read_text(encoding="utf-8")))
        labels.assert_called_once_with()
        plugins.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
