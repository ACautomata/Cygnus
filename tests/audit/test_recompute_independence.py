"""Import-graph independence of the independent recomputation scripts."""

from pathlib import Path

from tests.recompute_dependencies import RecomputeDependencyAudit
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = (
    ROOT / "proofs" / "verifiers" / "recompute_information_witness.py",
    ROOT / "proofs" / "verifiers" / "recompute_joint_policy.py",
    ROOT / "proofs" / "verifiers" / "recompute_estimator_study.py",
    ROOT / "proofs" / "verifiers" / "recompute_policy_optimization.py",
)


class TestRecomputeIndependence(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def test_recompute_scripts_have_no_project_imports(self):
        audit = RecomputeDependencyAudit(ROOT)
        for script in SCRIPTS:
            assert audit.project_dependencies(script) == (), script.name

    def test_dependency_audit_ignores_comments_and_follows_local_imports(self):
        tmp_path = self._make_tmp_path()
        root = tmp_path / "workspace"
        root.mkdir()
        (root / "clean.py").write_text(
            "# cygnus appears only in this comment and in a string\n"
            "TEXT = 'does not import cygnus'\n"
            "import json\n",
            encoding="utf-8",
        )
        (root / "helper.py").write_text(
            "from cygnus.audit.exact import ExactRational\n", encoding="utf-8"
        )
        (root / "broken.py").write_text(
            "import helper\n", encoding="utf-8"
        )
        audit = RecomputeDependencyAudit(root)
        assert audit.project_dependencies(root / "clean.py") == ()
        assert audit.project_dependencies(root / "broken.py") == (
            "cygnus.audit.exact",
        )
