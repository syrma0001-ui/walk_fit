"""CLI regression tests using the bundled, MIT-licensed sample model."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample" / "dummy.glb"


class CommandLineCounts(unittest.TestCase):
    def run_cli(self, script, model, args, output):
        env = dict(os.environ, WALK_FIT_LANG="en", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        return subprocess.run([sys.executable, str(ROOT / script), str(model), *args, "--out", str(output)],
                              cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=60)

    def test_invalid_glb_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            for option in ("--cycles", "--fps"):
                for value in ("0", "-1"):
                    with self.subTest(option=option, value=value):
                        output = Path(folder) / "bad.glb"
                        result = self.run_cli("walk.py", SAMPLE, [option, value], output)
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertIn(f"argument {option}:", result.stderr)
                        self.assertIn("positive integer", result.stderr)
                        self.assertNotIn("Traceback", result.stderr)
                        self.assertFalse(output.exists())

    def test_invalid_mmd_count_is_rejected_before_model_read(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "dummy.pmx"
            model.touch()
            output = Path(folder) / "bad.vmd"
            for value in ("0", "-1"):
                with self.subTest(value=value):
                    result = self.run_cli("walk.py", model, ["--cycles", value], output)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("argument --cycles:", result.stderr)
                    self.assertIn("positive integer", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertFalse(output.exists())

    def test_valid_sample_animation(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "walk.glb"
            result = self.run_cli("walk.py", SAMPLE, ["--cycles", "1", "--fps", "24", "--period", "1"], output)
            self.assertEqual(result.returncode, 0, result.stderr)
            with output.open("rb") as stream:
                magic, version, _ = struct.unpack("<4sII", stream.read(12))
                self.assertEqual((magic, version), (b"glTF", 2))
                length, kind = struct.unpack("<I4s", stream.read(8))
                self.assertEqual(kind, b"JSON")
                document = json.loads(stream.read(length))
                length, kind = struct.unpack("<I4s", stream.read(8))
                self.assertEqual(kind, b"BIN\x00")
                binary = stream.read(length)
            animation = document["animations"][-1]
            self.assertEqual(animation["name"], "walk_fit")
            for sampler in animation["samplers"]:
                accessor = document["accessors"][sampler["input"]]
                view = document["bufferViews"][accessor["bufferView"]]
                self.assertEqual(accessor["count"], 25)
                times = struct.unpack_from("<25f", binary, view.get("byteOffset", 0) + accessor.get("byteOffset", 0))
                self.assertEqual((times[0], times[-1]), (0.0, 1.0))
                self.assertTrue(all(y > x for x, y in zip(times, times[1:])))


if __name__ == "__main__":
    unittest.main()
