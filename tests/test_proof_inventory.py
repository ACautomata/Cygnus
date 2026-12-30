import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from microscopium import Manifest, SpecRegistry

from cygnus.cli.proof_inventory import ProofInventory
from cygnus.reward.formula import RewardFormula

ROOT = Path(__file__).resolve().parents[1]


class TestProofInventory(unittest.TestCase):
    def _lean_source(self, tmp_path):
        lean = tmp_path / "proofs/Frontier"
        lean.mkdir(parents=True)
        scripts = tmp_path / "cygnus/cli"
        scripts.mkdir(parents=True)
        (scripts / "proof_policy.json").write_text('{"python":[],"lean":[]}')
        return lean / "Sample.lean"

    def test_missing_pilot_function_is_a_gap_even_with_shared_theorem(self):
        registry = SpecRegistry()
        registry.collect(RewardFormula.compose)
        report = ProofInventory(ROOT).report(Manifest.build(registry.bindings).relations)
        assert not report["passed"]
        assert report["python"]["cygnus.reward.formula.RewardFormula.brier_term"]["status"] == "gap"
        assert report["python"]["cygnus.reward.formula.RewardFormula.compose"]["status"] == "bound"
        assert report["lean"]["Frontier.est_reward_simplify_of_valid"]["status"] == "bound"

    def test_all_existing_declarations_have_a_reviewed_disposition(self):
        report = ProofInventory(ROOT).report([])
        assert not report["errors"]
        for side in ("python", "lean"):
            assert report[side]
            for name, row in report[side].items():
                assert row["status"] in {"gap", "standalone", "engineering"}, name
                assert row["reason"].strip()
                if row["status"] == "gap":
                    assert row["owner"]

    def test_migration_queue_owns_new_targets_and_stale_exclusions(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        package = tmp_path / "cygnus"
        package.mkdir()
        (package / "new.py").write_text("class Adapter:\n    async def formula(self): pass\n")
        scripts = tmp_path / "cygnus/cli"
        scripts.mkdir(parents=True)
        (scripts / "proof_policy.json").write_text(
            '{"python":[{"owner":null,"reason":"retired","targets":["cygnus.old"]}],"lean":[]}'
        )
        report = ProofInventory(tmp_path).report([])
        assert not report["passed"]
        assert report["migration"]["#240"]["python"] == ["cygnus.new.Adapter.formula", "cygnus.old"]
        assert report["python"]["cygnus.old"]["status"] == "stale"

    def test_pilot_manifest_does_not_pass_full_inventory(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        registry = SpecRegistry()
        registry.collect(RewardFormula.compose)
        registry.collect(RewardFormula.brier_term)
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps(Manifest.build(registry.bindings).to_dict()))
        run = subprocess.run(
            [sys.executable, str(ROOT / "cygnus/cli/proof_inventory.py"), str(manifest)],
            capture_output=True, text=True,
        )
        assert run.returncode == 1
        queue = json.loads(run.stdout)["migration"]
        assert "#239" not in queue
        assert "cygnus.adapters.segment_actor.JointSegmentActorLoss.compute" in queue["#246"]["python"]
        assert "Frontier.Mechanism.impute_nil" in queue["#247"]["lean"]

    def test_lean_visibility_and_comments(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        lean_source = self._lean_source(tmp_path)
        source = lean_source
        source.write_text("""namespace Sample
/- outer /- inner -/
theorem phantom : True := trivial
-/
private theorem one : True := trivial
@[simp] protected lemma two : True := trivial
end Sample
""")
        report = ProofInventory(tmp_path).report([])
        assert set(report["lean"]) == {"Sample.one", "Sample.two"}
        source.write_text("theorem «unusual name» : True := trivial")
        with pytest.raises(ValueError, match="unsupported"):
            ProofInventory(tmp_path).report([])
        source.write_text("namespace Sample theorem hidden : True := trivial")
        with pytest.raises(ValueError, match="unsupported"):
            ProofInventory(tmp_path).report([])

    def test_only_namespaces_qualify_theorems_across_nested_sections(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        lean_source = self._lean_source(tmp_path)
        lean_source.write_text("""namespace A.B
noncomputable section
variable (x : Nat)
theorem t1 : True := trivial
section Scope
namespace C
section
theorem t2 : True := trivial
end
end Scope.C
end
theorem t3 : True := trivial
end B
theorem t4 : True := trivial
end A
theorem t5 : True := trivial
""")
        report = ProofInventory(tmp_path).report([])
        assert set(report["lean"]) == {"A.B.t1", "A.B.C.t2", "A.B.t3", "A.t4", "t5"}

    def test_unmatched_lean_end_names_the_file_and_command(self):
        for source in [
            "end", "end Missing", "namespace A\nend B", "namespace A\nend",
            "namespace A\nsection\nend A", "namespace A\nsection S\nend A",
            "namespace A.B\nend X.B", "section S\nend Outer.S",
        ]:
            with self.subTest(source=source):
                tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
                lean_source = self._lean_source(tmp_path)
                lean_source.write_text(source)
                with pytest.raises(ValueError, match="unmatched Lean end") as error:
                    ProofInventory(tmp_path).report([])
                assert "Sample.lean" in str(error.value)
                assert source.splitlines()[-1] in str(error.value)

    def test_mutual_block_inside_modified_section_preserves_namespace(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        lean_source = self._lean_source(tmp_path)
        lean_source.write_text("""module
namespace Outer
@[expose] public noncomputable meta section
mutual
theorem together : True := trivial
theorem other : True := trivial
end
end
theorem after : True := trivial
end Outer
""")
        report = ProofInventory(tmp_path).report([])
        assert set(report["lean"]) == {"Outer.together", "Outer.other", "Outer.after"}

    def test_unsupported_scope_commands_cannot_silently_change_names(self):
        for command in ["end A B", "end «A B»", "section «A B»"]:
            with self.subTest(command=command):
                tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
                lean_source = self._lean_source(tmp_path)
                lean_source.write_text(f"namespace A\n{command}\ntheorem t : True := trivial")
                with pytest.raises(ValueError, match="unsupported declaration"):
                    ProofInventory(tmp_path).report([])
