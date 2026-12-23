"""Unit & contract tests for BimbaKaaval Stage 2 restoration pipeline."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from stage2_restore import (  # noqa: E402
    adaptive_wiener_filter,
    add_gamma_speckle,
    compute_enl,
    frost_filter,
    homomorphic_wiener_haar_despeckle,
    lee_filter,
    restore_clahe_first,
    restore_despeckle_first,
    srad_filter,
)

MANIFEST_PATH = Path("data/splits/manifest.csv")
RESTORED_DIR = Path("data/processed/restored")
NOREF_CSV = Path("outputs/tables/exp1_despeckle_noref.csv")
SYNTH_CSV = Path("outputs/tables/exp1_despeckle_synthetic.csv")
SUMMARY_JSON = Path("outputs/stage2_summary.json")


class TestStage2Filters(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(123)
        base = np.full((64, 64), 0.35, dtype=np.float64)
        base[16:48, 16:48] = 0.70
        self.clean = base
        self.noisy = add_gamma_speckle(base, looks=8.0, rng=rng)
        self.zeros = np.zeros((64, 64), dtype=np.float64)
        self.const = np.full((64, 64), 0.5, dtype=np.float64)

    def test_filters_finite_bounded_and_safe_on_flat_inputs(self) -> None:
        fns = [
            adaptive_wiener_filter,
            homomorphic_wiener_haar_despeckle,
            lee_filter,
            frost_filter,
            srad_filter,
            restore_clahe_first,
        ]
        for arr in (self.zeros, self.const, self.noisy):
            for fn in fns:
                out = fn(arr)
                self.assertEqual(out.shape, arr.shape)
                self.assertTrue(np.all(np.isfinite(out)), f"Non-finite output from {fn.__name__}")
                self.assertGreaterEqual(float(out.min()), 0.0)
                self.assertLessEqual(float(out.max()), 1.0)

    def test_despeckle_first_deterministic_and_improves_enl(self) -> None:
        d1, f1 = restore_despeckle_first(self.noisy)
        d2, f2 = restore_despeckle_first(self.noisy)
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(f1, f2)

        bg = np.zeros((64, 64), dtype=bool)
        bg[20:44, 20:44] = True
        enl_noisy = compute_enl(self.noisy, bg)
        enl_desp = compute_enl(d1, bg)
        self.assertGreater(enl_desp, enl_noisy)


class TestStage2Artifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not SUMMARY_JSON.exists():
            raise unittest.SkipTest("stage2_summary.json not generated yet; run src/stage2_restore.py")
        cls.df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
        cls.kept = cls.df[cls.df["keep_for_eval"] == True]  # noqa: E712

    def test_restored_npz_count_and_schema(self) -> None:
        self.assertEqual(len(self.kept), 871)
        expected_keys = {"img_despeckled_u8", "img_final_u8", "img_inv_clahe_first_u8"}
        for sid in self.kept["scan_id"].tolist():
            p = RESTORED_DIR / f"{sid}.npz"
            self.assertTrue(p.exists(), f"Missing restored shard: {p}")

        # Inspect sample across BUSI (benign/malignant/normal) & BrEaST
        sample_ids = [
            self.kept[(self.kept["dataset"] == "BUSI") & (self.kept["orig_class"] == "benign")].iloc[0]["scan_id"],
            self.kept[(self.kept["dataset"] == "BUSI") & (self.kept["orig_class"] == "malignant")].iloc[0]["scan_id"],
            self.kept[(self.kept["dataset"] == "BUSI") & (self.kept["orig_class"] == "normal")].iloc[0]["scan_id"],
            self.kept[self.kept["dataset"] == "BrEaST"].iloc[0]["scan_id"],
        ]
        for sid in sample_ids:
            with np.load(RESTORED_DIR / f"{sid}.npz") as data:
                self.assertEqual(set(data.files), expected_keys)
                for k in expected_keys:
                    self.assertEqual(data[k].shape, (256, 256))
                    self.assertEqual(data[k].dtype, np.uint8)

    def test_tables_figures_and_summary_exist(self) -> None:
        self.assertTrue(NOREF_CSV.exists())
        self.assertTrue(SYNTH_CSV.exists())
        self.assertTrue(Path("outputs/figures/exp1_despeckle_grid.png").exists())
        self.assertTrue(Path("outputs/figures/exp2_order_ablation.png").exists())

        nr = pd.read_csv(NOREF_CSV)
        self.assertEqual(set(nr["dataset"].unique().tolist()), {"BUSI", "BrEaST", "ALL"})
        self.assertEqual(len(nr), 21)

        sy = pd.read_csv(SYNTH_CSV)
        self.assertEqual(set(sy["looks"].unique().tolist()), {4, 8, 16})
        self.assertEqual(len(sy), 21)

        summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["counts"]["restored_scans"], 871)


if __name__ == "__main__":
    unittest.main()
