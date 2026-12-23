"""Unit & contract tests for BimbaKaaval Stage 3 segmentation & unified handoff bundles."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from stage3_segment import compute_guard_bbox  # noqa: E402

MANIFEST_PATH = Path("data/splits/manifest.csv")
BUNDLES_DIR = Path("data/processed/bundles")
SEG_CSV = Path("outputs/tables/exp2_seg_dice.csv")
SUMMARY_JSON = Path("outputs/stage3_summary.json")

REQUIRED_HANDOFF_KEYS = {
    "img_raw",
    "img_despeckle_first",
    "img_clahe_first",
    "m_roi_auto",
    "m_roi_gt",
    "m_nroi_auto",
    "m_nroi_gt",
    "bbox_auto",
    "bbox_gt",
}


class TestStage3Logic(unittest.TestCase):
    def test_guard_bbox_corner_clamping(self) -> None:
        # Near top-left corner: must clamp corners, NOT shift right/bottom edge
        gx, gy, gw, gh = compute_guard_bbox((2, 1, 20, 30), margin=4, size=256)
        self.assertEqual((gx, gy), (0, 0))
        self.assertEqual((gx + gw, gy + gh), (26, 35))

        # Near bottom-right corner
        gx, gy, gw, gh = compute_guard_bbox((240, 245, 16, 11), margin=4, size=256)
        self.assertEqual((gx, gy), (236, 241))
        self.assertEqual((gx + gw, gy + gh), (256, 256))


class TestStage3Artifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not SUMMARY_JSON.exists():
            raise unittest.SkipTest("stage3_summary.json not generated yet; run src/stage3_segment.py")
        cls.df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
        cls.kept = cls.df[cls.df["keep_for_eval"] == True]  # noqa: E712
        cls.seg = pd.read_csv(SEG_CSV)

    def test_bundle_count_dtypes_and_invariants(self) -> None:
        self.assertEqual(len(self.kept), 871)
        self.assertEqual(len(self.seg), 871)

        for _, row in self.kept.iterrows():
            bp = BUNDLES_DIR / str(row["dataset"]) / f"{row['scan_id']}.npz"
            self.assertTrue(bp.exists(), f"Missing bundle: {bp}")

        # Verify exact dtypes & ROI/NROI disjointness on sample across classes/datasets
        samples = [
            self.kept[(self.kept["dataset"] == "BUSI") & (self.kept["orig_class"] == "normal")].iloc[0],
            self.kept[(self.kept["dataset"] == "BUSI") & (self.kept["orig_class"] == "benign")].iloc[0],
            self.kept[(self.kept["dataset"] == "BUSI") & (self.kept["orig_class"] == "malignant")].iloc[0],
            self.kept[self.kept["dataset"] == "BrEaST"].iloc[0],
        ]
        for row in samples:
            bp = BUNDLES_DIR / str(row["dataset"]) / f"{row['scan_id']}.npz"
            with np.load(bp) as data:
                self.assertTrue(REQUIRED_HANDOFF_KEYS.issubset(set(data.files)))
                for img_k in ("img_raw", "img_despeckle_first", "img_clahe_first"):
                    self.assertEqual(data[img_k].shape, (256, 256))
                    self.assertEqual(data[img_k].dtype, np.float32)
                    self.assertGreaterEqual(float(data[img_k].min()), 0.0)
                    self.assertLessEqual(float(data[img_k].max()), 1.0)
                for m_k in ("m_roi_auto", "m_roi_gt", "m_nroi_auto", "m_nroi_gt"):
                    self.assertEqual(data[m_k].shape, (256, 256))
                    self.assertEqual(data[m_k].dtype, np.uint8)
                    self.assertTrue(set(np.unique(data[m_k]).tolist()).issubset({0, 1}))
                # Guarded NROI must NEVER overlap ROI pixels
                self.assertEqual(int((data["m_roi_auto"] & data["m_nroi_auto"]).sum()), 0)
                self.assertEqual(int((data["m_roi_gt"] & data["m_nroi_gt"]).sum()), 0)
                for b_k in ("bbox_auto", "bbox_gt"):
                    self.assertEqual(data[b_k].shape, (4,))
                    self.assertEqual(data[b_k].dtype, np.int32)
                if bool(row["is_normal"]):
                    np.testing.assert_array_equal(data["bbox_auto"], np.array([64, 64, 128, 128], dtype=np.int32))
                    np.testing.assert_array_equal(data["bbox_gt"], np.array([64, 64, 128, 128], dtype=np.int32))

    def test_summary_and_figure(self) -> None:
        self.assertTrue(Path("outputs/figures/exp2_roi_guard_overlay.png").exists())
        summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["counts"]["bundles_written"], 871)


if __name__ == "__main__":
    unittest.main()
