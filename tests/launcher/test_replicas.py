import os
import signal
from contextlib import redirect_stderr
from types import SimpleNamespace
import tempfile
import unittest
from io import StringIO
from unittest.mock import patch

import pytest

from cygnus.cli import main

from pathlib import Path


class CliScenario:
    def run_replica_script(self, tmp_path, model, extra_env=None, replicas="1"):
        log_dir = tmp_path / "serve-logs"
        environment = {"REPLICAS": replicas, **(extra_env or {})}
        stderr = StringIO()
        with (
            patch.dict(os.environ, environment, clear=True),
            redirect_stderr(stderr),
            patch("subprocess.Popen") as spawn,
        ):
            spawn.return_value.pid = 43210
            code = main(
                [
                    "eval",
                    "serve-replicas",
                    "start",
                    model,
                    "served",
                    str(log_dir),
                    "18000",
                ]
            )
        return (
            SimpleNamespace(returncode=code, stderr=stderr.getvalue()),
            log_dir,
            spawn.call_args_list,
        )


scenario = CliScenario()


class TestReplicaCli(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_replica_server_uses_external_model_and_hf_paths(self):
        tmp_path = self._tmp_path()
        model = "/openbayes/checkpoint-volume/rlcr"
        result, logs, calls = scenario.run_replica_script(
            tmp_path,
            model,
            {"HF_HOME": str(tmp_path), "CARD_OFFSET": "7", "MAX_MODEL_LEN": "16384"},
        )
        assert result.returncode == 0
        (call,) = calls
        assert call.kwargs["start_new_session"]
        assert call.kwargs["env"]["HF_HOME"] == str(tmp_path)
        assert call.kwargs["env"]["HIP_VISIBLE_DEVICES"] == "7"
        assert call.kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        argv = call.args[0]
        assert (
            model in argv
            and "--no-enable-prefix-caching" in argv
            and "--no-async-scheduling" in argv
        )
        assert argv[argv.index("--max-model-len") + 1] == "16384"
        assert (logs / "replica-0.log").exists()
        pid = logs / "replica-0.pid"
        assert pid.read_text().strip() == "43210"
        with patch("os.killpg") as terminate:
            assert main(["eval", "serve-replicas", "stop", str(logs)]) == 0
            terminate.assert_called_once_with(43210, signal.SIGTERM)
        assert not pid.exists()

    def test_wait_checks_all_ports_and_reports_timeout(self):
        with patch("urllib.request.urlopen") as probe:
            assert main(["eval", "serve-replicas", "wait", "8001", "2", "0"]) == 0
            assert [call.args[0] for call in probe.call_args_list] == [
                "http://127.0.0.1:8001/v1/models",
                "http://127.0.0.1:8002/v1/models",
            ]
            probe.side_effect = TimeoutError
            assert main(["eval", "serve-replicas", "wait", "8001", "1", "0"]) == 1

    def test_replica_server_fails_fast_when_hub_model_has_no_hf_home(self):
        tmp_path = self._tmp_path()
        result, log_dir, capture = scenario.run_replica_script(
            tmp_path, "mehuldamani/big-math-digits-v2-brier-base-tabc"
        )

        assert result.returncode != 0
        assert "HF_HOME" in result.stderr
        assert not log_dir.exists()
        assert not capture

    def test_replica_server_allows_a_local_model_directory_without_hf_home(self):
        tmp_path = self._tmp_path()
        local_model = tmp_path / "checkpoint"
        local_model.mkdir()

        result, _, capture = scenario.run_replica_script(tmp_path, str(local_model))

        assert result.returncode == 0, result.stderr
        assert str(local_model) in capture[0].args[0]
        assert capture[0].kwargs["env"]["HF_HUB_OFFLINE"] == "1"

    def test_replica_server_rejects_a_non_numeric_card_offset(self):
        tmp_path = self._tmp_path()
        local_model = tmp_path / "checkpoint"
        local_model.mkdir()

        result, log_dir, capture = scenario.run_replica_script(
            tmp_path, str(local_model), extra_env={"CARD_OFFSET": "two"}
        )

        assert result.returncode != 0
        assert "CARD_OFFSET" in result.stderr
        assert not log_dir.exists()
        assert not capture

    def test_replica_server_rejects_a_negative_card_offset(self):
        tmp_path = self._tmp_path()
        local_model = tmp_path / "checkpoint"
        local_model.mkdir()

        result, log_dir, _ = scenario.run_replica_script(
            tmp_path, str(local_model), extra_env={"CARD_OFFSET": "-1"}
        )

        assert result.returncode != 0
        assert "CARD_OFFSET" in result.stderr
        assert not log_dir.exists()

    def test_replica_server_rejects_an_invalid_replica_count(self):
        tmp_path = self._tmp_path()
        local_model = tmp_path / "checkpoint"
        local_model.mkdir()

        for replicas in ("0", "eight", "-2"):
            result, log_dir, _ = scenario.run_replica_script(
                tmp_path, str(local_model), replicas=replicas
            )
            assert result.returncode != 0
            assert "REPLICAS" in result.stderr
            assert not log_dir.exists()

    def test_replica_server_maps_card_offset_across_replicas(self):
        tmp_path = self._tmp_path()
        local_model = tmp_path / "checkpoint"
        local_model.mkdir()

        result, _, capture = scenario.run_replica_script(
            tmp_path,
            str(local_model),
            extra_env={"CARD_OFFSET": "2"},
            replicas="3",
        )

        assert result.returncode == 0, result.stderr
        assert [call.kwargs["env"]["HIP_VISIBLE_DEVICES"] for call in capture] == [
            "2",
            "3",
            "4",
        ]

    def test_replica_server_rejects_an_empty_hf_home_for_a_hub_model(self):
        tmp_path = self._tmp_path()
        result, log_dir, _ = scenario.run_replica_script(
            tmp_path, "org/model", extra_env={"HF_HOME": ""}
        )

        assert result.returncode != 0
        assert "HF_HOME" in result.stderr
        assert not log_dir.exists()

    def test_replica_server_rejects_a_max_model_len_below_the_eval_minimum(self):
        tmp_path = self._tmp_path()
        local_model = tmp_path / "checkpoint"
        local_model.mkdir()

        result, log_dir, capture = scenario.run_replica_script(
            tmp_path, str(local_model), extra_env={"MAX_MODEL_LEN": "6144"}
        )

        assert result.returncode != 0
        assert "MAX_MODEL_LEN" in result.stderr
        assert "12288" in result.stderr
        assert not log_dir.exists()
        assert not capture

    def test_replica_server_rejects_a_non_numeric_max_model_len(self):
        for value in ["zero", "-1", "12k"]:
            with self.subTest(value=value):
                tmp_path = self._tmp_path()
                local_model = tmp_path / "checkpoint"
                local_model.mkdir()

                result, log_dir, capture = scenario.run_replica_script(
                    tmp_path, str(local_model), extra_env={"MAX_MODEL_LEN": value}
                )

                assert result.returncode != 0
                assert "MAX_MODEL_LEN" in result.stderr
                assert not log_dir.exists()
                assert not capture

    def test_replica_server_passes_the_default_max_model_len_to_vllm(self):
        tmp_path = self._tmp_path()
        local_model = tmp_path / "checkpoint"
        local_model.mkdir()

        result, _, capture = scenario.run_replica_script(tmp_path, str(local_model))

        assert result.returncode == 0, result.stderr
        arguments = capture[0].args[0]
        index = arguments.index("--max-model-len")
        assert arguments[index + 1] == "12288"
