"""Unit tests for the unified `spatial-imc` CLI."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

from spatial_imc import __version__
from spatial_imc.cli import build_parser, main


class CliTests(unittest.TestCase):
    def test_help_and_version_flags(self):
        proc = subprocess.run(
            [sys.executable, "-m", "spatial_imc.cli", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(__version__, proc.stdout)

        for sub in ("serve", "ablate", "check-specs"):
            proc = subprocess.run(
                [sys.executable, "-m", "spatial_imc.cli", sub, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_check_specs_subcommand_passes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["check-specs", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertGreaterEqual(len(payload["specs"]), 4)

    def test_parser_subcommands_registered(self):
        parser = build_parser()
        args = parser.parse_args(["serve", "--port", "9001", "--host", "0.0.0.0"])
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.port, 9001)
        self.assertEqual(args.host, "0.0.0.0")


if __name__ == "__main__":
    unittest.main()
