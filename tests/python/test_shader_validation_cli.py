"""Exercise shader backend selection through the standalone verifier."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

VALIDATOR = Path(__file__).resolve().parents[2] / "tools/validate_shaders.py"


class ShaderValidationCliTest(unittest.TestCase):
    def run_fixture(self, *, options=(), hlsl=False, compiler=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tools = root / "tools"
            shaders = root / "shaders"
            binaries = root / "bin"
            for folder in (tools, shaders, binaries):
                folder.mkdir()
            command = tools / VALIDATOR.name
            shutil.copy2(VALIDATOR, command)
            (shaders / "fixture.wgsl").write_text("@compute @workgroup_size(1) fn main() {}\n")
            if hlsl:
                (shaders / "fixture.hlsl").write_text("[numthreads(1,1,1)] void CSMain() {}\n")
            stub = binaries / "cargo"
            stub.write_text("#!/bin/sh\nprintf 'WGSL backend called\\n'\n")
            stub.chmod(0o755)
            if compiler:
                glslang = binaries / "glslangValidator"
                glslang.write_text("#!/bin/sh\nprintf 'HLSL backend called\\n'\n")
                glslang.chmod(0o755)
            # Make absence/presence of shader tooling independent of the host.
            which = binaries / "which"
            which.write_text("#!/bin/sh\ncommand -v \"$1\"\n")
            which.chmod(0o755)
            return subprocess.run(
                [sys.executable, str(command), *options],
                cwd=root,
                env=dict(os.environ, PATH=str(binaries)),
                capture_output=True,
                text=True,
                timeout=10,
            )

    def test_default_does_not_require_hlsl_tooling_for_wgsl_only_tree(self):
        run = self.run_fixture()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("WGSL backend called", run.stdout)

    def test_explicit_empty_hlsl_suite_is_not_a_pass(self):
        run = self.run_fixture(options=("--hlsl-only",), compiler=True)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("No .hlsl files", run.stderr)
        self.assertNotIn("WGSL backend called", run.stdout)

    def test_existing_hlsl_never_silently_skips_the_missing_compiler(self):
        run = self.run_fixture(hlsl=True)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("glslangValidator not found", run.stderr)
        self.assertIn("WGSL backend called", run.stdout)


if __name__ == "__main__":
    unittest.main()
