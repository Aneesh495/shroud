"""CLI checks that must not depend on a graphics toolchain."""
from pathlib import Path
import subprocess
import sys
import unittest


class ShaderSelectionTests(unittest.TestCase):
    def test_conflicting_only_flags_cannot_skip_both_backends(self):
        script = Path(__file__).resolve().parents[2] / "tools" / "validate_shaders.py"
        for flags in (("--hlsl-only", "--wgsl-only"), ("--wgsl-only", "--hlsl-only")):
            with self.subTest(flags=flags):
                result = subprocess.run([sys.executable, str(script), *flags],
                                        text=True, capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("not allowed with argument", result.stderr)


if __name__ == "__main__":
    unittest.main()
