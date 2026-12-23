import unittest
import numpy as np

from nibble_bench.reference import (
    pack_int4_nibbles,
    unpack_int4_nibbles,
    quantize_w4_groupwise,
    dequantize_w4_groupwise,
    w4a16_reference_numpy,
)
from nibble_bench.verify import run_verification
from nibble_bench.bench import run_benchmark, BenchShape


class TestW4A16ReferenceAndHarness(unittest.TestCase):
    def test_nibble_pack_unpack_roundtrip_all_values(self):
        vals = np.arange(-8, 8, dtype=np.int8).reshape(2, 8)
        packed = pack_int4_nibbles(vals)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed.shape, (2, 4))
        unpacked = unpack_int4_nibbles(packed)
        np.testing.assert_array_equal(unpacked, vals)

    def test_quantize_dequantize_bounded_error(self):
        rng = np.random.default_rng(7)
        w = rng.standard_normal((64, 256)).astype(np.float32)
        packed, scales = quantize_w4_groupwise(w, group_size=64)
        deq = dequantize_w4_groupwise(packed, scales, group_size=64)
        max_step = float(np.max(scales.astype(np.float32))) * 0.55
        self.assertLessEqual(float(np.max(np.abs(w - deq))), max_step)

    def test_zero_row_quantization_no_nan(self):
        w = np.zeros((16, 128), dtype=np.float32)
        packed, scales = quantize_w4_groupwise(w, group_size=64)
        self.assertTrue(np.all(scales > 0), "FP16 scales must remain strictly positive (no subnormal underflow)")
        x = np.ones((4, 128), dtype=np.float16)
        y = w4a16_reference_numpy(x, packed, scales, group_size=64)
        self.assertFalse(np.isnan(y).any())
        self.assertFalse(np.isinf(y).any())
        np.testing.assert_allclose(y, 0.0, atol=1e-4)

    def test_verification_suite_passes(self):
        report = run_verification(backend="numpy_tiled", seed=42)
        self.assertTrue(report["all_passed"], f"Verification failed: {report}")
        self.assertEqual(report["passed_count"], report["total_count"])

    def test_benchmark_runner_smoke(self):
        report = run_benchmark(
            backend="numpy_ref",
            warmup=1,
            iters=2,
            shapes=[BenchShape("smoke", m=2, n=64, k=128, group_size=64)],
        )
        self.assertEqual(len(report["results"]), 1)
        self.assertGreater(report["results"][0]["median_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
