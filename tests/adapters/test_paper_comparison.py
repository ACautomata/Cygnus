import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "configs" / "eval" / "paper-reference.json"


class ComparisonFixtures:
    """Writes complete summary.json inputs at the public file boundary."""

    def write_results(self, tmp_path):
        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
        paths = {}
        for model_name in reference["models"]:
            rows = [
                {
                    "model": model_name,
                    "dataset": dataset["name"],
                    "n": dataset["n"],
                    "accuracy": 0.5,
                    "auroc": 0.6,
                    "brier_score": 0.2,
                    "ece": 0.1,
                    "mean_confidence": 0.5,
                    "parse_failures": 0,
                    "reask_count": 0,
                    "judge_parse_failures": 0,
                }
                for dataset in reference["datasets"]
            ]
            averages = {
                "accuracy": 0.5,
                "auroc": 0.6,
                "brier_score": 0.2,
                "ece": 0.1,
            }
            payload = {
                "metadata": {
                    "datasets": [
                        {"name": dataset["name"], "limit": None}
                        for dataset in reference["datasets"]
                    ]
                },
                "results": rows,
                "summary": {
                    "models": [
                        {
                            "model": model_name,
                            "id_average": {"datasets": 3, **averages},
                            "ood_average": {"datasets": 5, **averages},
                        }
                    ]
                },
            }
            path = tmp_path / f"{model_name}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            paths[model_name] = path
        return paths

    def load_command_module(self):
        path = ROOT / "scripts" / "compare_paper_eval.py"
        spec = importlib.util.spec_from_file_location("compare_paper_eval", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def test_comparison_command_writes_paper_and_cygnus_metrics_side_by_side(
    tmp_path,
):
    fixtures = ComparisonFixtures()
    paths = fixtures.write_results(tmp_path)
    output = tmp_path / "comparison.md"
    command = fixtures.load_command_module().PaperComparisonCommand()

    exit_code = command.run(
        [
            "--reference",
            str(REFERENCE),
            "--result",
            f"RLCR-math={paths['RLCR-math']}",
            "--result",
            f"RLVR-math={paths['RLVR-math']}",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    table = output.read_text(encoding="utf-8")
    assert (
        "| RLCR-math | MATH-500 | 500 | 59.80 | 50.00 | 0.67 | "
        "0.6000 | 0.23 | 0.2000 | 0.12 | 0.1000 |"
    ) in table
    assert (
        "| RLCR-math | ID average (3 datasets) | — | 72.70 | 50.00 | "
        "0.67 | 0.6000 | 0.17 | 0.2000 | 0.10 | 0.1000 |"
    ) in table
    assert (
        "| RLVR-math | OOD average (5 datasets) | — | 52.50 | 50.00 | "
        "0.52 | 0.6000 | 0.49 | 0.2000 | 0.49 | 0.1000 |"
    ) in table
    assert table.count("| RLCR-math |") == 10
    assert table.count("| RLVR-math |") == 10


def test_comparison_rejects_a_smoke_result_as_a_full_paper_result(tmp_path):
    fixtures = ComparisonFixtures()
    paths = fixtures.write_results(tmp_path)
    payload = json.loads(paths["RLCR-math"].read_text(encoding="utf-8"))
    payload["results"][0]["n"] = 20
    paths["RLCR-math"].write_text(json.dumps(payload), encoding="utf-8")
    command = fixtures.load_command_module().PaperComparisonCommand()

    with pytest.raises(ValueError, match="MATH-500.*500.*20"):
        command.run(
            [
                "--reference",
                str(REFERENCE),
                "--result",
                f"RLCR-math={paths['RLCR-math']}",
                "--result",
                f"RLVR-math={paths['RLVR-math']}",
            ]
        )


def test_comparison_rejects_a_missing_benchmark(tmp_path):
    fixtures = ComparisonFixtures()
    paths = fixtures.write_results(tmp_path)
    payload = json.loads(paths["RLVR-math"].read_text(encoding="utf-8"))
    payload["results"] = [
        row for row in payload["results"] if row["dataset"] != "GPQA"
    ]
    paths["RLVR-math"].write_text(json.dumps(payload), encoding="utf-8")
    command = fixtures.load_command_module().PaperComparisonCommand()

    with pytest.raises(ValueError, match="RLVR-math.*missing.*GPQA"):
        command.run(
            [
                "--reference",
                str(REFERENCE),
                "--result",
                f"RLCR-math={paths['RLCR-math']}",
                "--result",
                f"RLVR-math={paths['RLVR-math']}",
            ]
        )
