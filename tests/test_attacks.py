"""Unit tests for BimbaKaaval Exp 4 telemedicine attack & quadrant tamper suite."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from attacks import apply_attack_suite, get_quadrant_slices  # noqa: E402


class TestAttackSuite(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        img = rng.integers(40, 200, size=(256, 256), dtype=np.uint8)
        # Add dark synthetic tumor inside central ROI
        img[80:160, 80:160] = rng.integers(10, 45, size=(80, 80), dtype=np.uint8)
        self.img = img
        self.bbox = (80, 80, 80, 80)

    def test_attack_suite_contract_and_determinism(self) -> None:
        s1 = apply_attack_suite(self.img, self.bbox, seed=42)
        s2 = apply_attack_suite(self.img, self.bbox, seed=42)
        self.assertEqual(set(s1.keys()), set(s2.keys()))

        expected_keys = {
            "clean",
            "jpeg_qf90",
            "jpeg_qf75",
            "jpeg_qf50",
            "gauss_sigma_0.01",
            "gauss_sigma_0.02",
            "gauss_sigma_0.03",
            "copymove_q1",
            "copymove_q2",
            "copymove_q3",
            "copymove_q4",
            "erase_q1",
            "erase_q2",
            "erase_q3",
            "erase_q4",
            "combo_cm_q1_erase_q4",
        }
        self.assertTrue(expected_keys.issubset(set(s1.keys())))

        quads = get_quadrant_slices(self.bbox, self.img.shape)
        for name, (arr, flags) in s1.items():
            self.assertEqual(arr.shape, (256, 256))
            self.assertEqual(arr.dtype, np.uint8)
            self.assertEqual(flags.shape, (4,))
            self.assertEqual(flags.dtype, bool)
            np.testing.assert_array_equal(arr, s2[name][0])
            np.testing.assert_array_equal(flags, s2[name][1])

            # Tamper attacks must modify ONLY the flagged quadrants (zero collateral edits)
            if name.startswith("copymove_") or name.startswith("erase_") or name == "combo_cm_q1_erase_q4":
                self.assertTrue(flags.any())
                diff = arr != self.img
                for q_idx, (x1, y1, x2, y2) in enumerate(quads):
                    if flags[q_idx]:
                        self.assertTrue(np.any(diff[y1:y2, x1:x2]), f"{name} did not modify flagged Q{q_idx + 1}")
                    else:
                        self.assertFalse(np.any(diff[y1:y2, x1:x2]), f"{name} leaked into unflagged Q{q_idx + 1}")
            else:
                self.assertFalse(flags.any())

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            apply_attack_suite(self.img.astype(np.float32), self.bbox)
        with self.assertRaises(ValueError):
            apply_attack_suite(self.img, (10, 10, 0, 10))


if __name__ == "__main__":
    unittest.main()
