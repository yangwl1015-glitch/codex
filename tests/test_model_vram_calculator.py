import subprocess
import sys
import unittest

from model_vram_calculator import estimate_vram, parse_model_size


class ParseModelSizeTests(unittest.TestCase):
    def test_parses_billions(self):
        self.assertEqual(parse_model_size("7B"), 7_000_000_000)

    def test_parses_decimals(self):
        self.assertEqual(parse_model_size("0.5B"), 500_000_000)

    def test_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            parse_model_size("seven billion")


class EstimateVramTests(unittest.TestCase):
    def test_7b_fp16_estimate(self):
        result = estimate_vram("7B", precision="fp16", runtime_overhead_percent=10)
        self.assertEqual(result.parameters, 7_000_000_000)
        self.assertAlmostEqual(result.weight_gib, 13.0385, places=3)
        self.assertAlmostEqual(result.recommended_gib, 14.3424, places=3)

    def test_int4_reduces_memory(self):
        fp16 = estimate_vram("7B", precision="fp16", runtime_overhead_percent=0)
        int4 = estimate_vram("7B", precision="int4", runtime_overhead_percent=0)
        self.assertLess(int4.weight_gib, fp16.weight_gib)
        self.assertAlmostEqual(int4.weight_gib * 4, fp16.weight_gib, places=3)

    def test_negative_overhead_is_rejected(self):
        with self.assertRaises(ValueError):
            estimate_vram("7B", runtime_overhead_percent=-1)


class CliTests(unittest.TestCase):
    def test_json_output(self):
        completed = subprocess.run(
            [sys.executable, "model_vram_calculator.py", "13B", "--precision", "int8", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn('"parameters": 13000000000', completed.stdout)
        self.assertIn('"precision": "int8"', completed.stdout)


if __name__ == "__main__":
    unittest.main()
