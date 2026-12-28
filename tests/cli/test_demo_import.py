"""Public Python entry points for the scoring demo."""

import subprocess
import sys
import unittest


class TestDemoImport(unittest.TestCase):
    def test_legacy_demo_import_loads_only_on_request(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """import sys
import cygnus.cli
assert 'cygnus.cli.demo' not in sys.modules
from cygnus.cli import main, DemoCommand
from cygnus.cli.demo import DemoCommand as Demo
assert DemoCommand is Demo and callable(main)
""",
            ],
            check=True,
        )
