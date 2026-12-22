"""Contract & anti-leakage tests for BimbaKaaval Stage 1 ingestion outputs."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_PATH = Path("data/splits/manifest.csv")
PROCESSED_DIR = Path("data/processed")
EXPECTED_NPZ_KEYS = {
    "img_raw_u8",
    "gt_mask_u8",
    "other_mask_u8",
    "orig_hw",
    "gt_bbox_xywh",
    "gt_guard_xywh",
}


class TestStage1Outputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not MANIFEST_PATH.exists():
            raise unittest.SkipTest("manifest.csv not generated yet; run src/stage1_ingest.py first")
        cls.df = pd.read_csv(MANIFEST_PATH, keep_default_na=False)

    def test_row_counts_and_datasets(self) -> None:
        self.assertEqual(len(self.df), 1036)
        self.assertEqual(int((self.df["dataset"] == "BUSI").sum()), 780)
        self.assertEqual(int((self.df["dataset"] == "BrEaST").sum()), 256)
        self.assertEqual(self.df["scan_id"].nunique(), 1036)

    def test_busi_raw_and_multimask_counts(self) -> None:
        busi = self.df[self.df["dataset"] == "BUSI"]
        self.assertEqual(busi["orig_class"].value_counts().to_dict(), {"benign": 437, "malignant": 210, "normal": 133})
        self.assertEqual(int((busi["is_multi_mask"] == True).sum()), 17)  # noqa: E712

    def test_breast_labels_and_exclusions(self) -> None:
        br = self.df[self.df["dataset"] == "BrEaST"]
        self.assertEqual(br["orig_class"].value_counts().to_dict(), {"benign": 154, "malignant": 98, "normal": 4})
        ext = br[br["keep_for_eval"] == True]  # noqa: E712
        self.assertEqual(len(ext), 252)
        self.assertEqual(ext["label_2class"].value_counts().to_dict(), {0: 154, 1: 98})
        self.assertTrue((ext["split_role"] == "external_test").all())
        self.assertTrue((ext["fold"] == -1).all())

        excl = br[br["keep_for_eval"] == False]  # noqa: E712
        self.assertEqual(
            sorted(excl["scan_id"].tolist()),
            ["breast_case045", "breast_case061", "breast_case209", "breast_case213"],
        )
        self.assertEqual(int((br["n_other_masks"] > 0).sum()), 7)

    def test_zero_duplicate_leakage_across_folds(self) -> None:
        busi = self.df[self.df["dataset"] == "BUSI"]
        conflicts = busi[busi["dup_conflict_class"] == True]  # noqa: E712
        self.assertTrue((conflicts["keep_for_eval"] == False).all())  # noqa: E712

        kept = busi[busi["keep_for_eval"] == True].reset_index(drop=True)  # noqa: E712
        self.assertEqual(set(kept["fold"].unique().tolist()), {0, 1, 2, 3, 4})
        self.assertTrue((busi[busi["keep_for_eval"] == False]["fold"] == -1).all())  # noqa: E712

        hashes = [int(h, 16) for h in kept["phash_64"].tolist()]
        folds = kept["fold"].tolist()
        for i in range(len(hashes)):
            for j in range(i + 1, len(hashes)):
                self.assertGreater(
                    (hashes[i] ^ hashes[j]).bit_count(),
                    4,
                    f"pHash leak between {kept.loc[i, 'scan_id']} (fold {folds[i]}) "
                    f"and {kept.loc[j, 'scan_id']} (fold {folds[j]})",
                )

    def test_guard_bbox_clamping_and_normal_roi(self) -> None:
        busi_norm = self.df[(self.df["dataset"] == "BUSI") & (self.df["is_normal"] == True)]  # noqa: E712
        self.assertTrue((busi_norm["gt_bbox_x"] == 64).all())
        self.assertTrue((busi_norm["gt_bbox_y"] == 64).all())
        self.assertTrue((busi_norm["gt_bbox_w"] == 128).all())
        self.assertTrue((busi_norm["gt_bbox_h"] == 128).all())
        self.assertTrue((busi_norm["guard_bbox_x"] == 60).all())
        self.assertTrue((busi_norm["guard_bbox_y"] == 60).all())
        self.assertTrue((busi_norm["guard_bbox_w"] == 136).all())
        self.assertTrue((busi_norm["guard_bbox_h"] == 136).all())

        lesions = self.df[(self.df["keep_for_eval"] == True) & (self.df["is_normal"] == False)]  # noqa: E712
        for _, row in lesions.iterrows():
            gx, gy, gw, gh = int(row["guard_bbox_x"]), int(row["guard_bbox_y"]), int(row["guard_bbox_w"]), int(row["guard_bbox_h"])
            bx, by, bw, bh = int(row["gt_bbox_x"]), int(row["gt_bbox_y"]), int(row["gt_bbox_w"]), int(row["gt_bbox_h"])
            self.assertGreaterEqual(gx, 0)
            self.assertGreaterEqual(gy, 0)
            self.assertLessEqual(gx + gw, 256)
            self.assertLessEqual(gy + gh, 256)
            self.assertEqual(gx, max(0, bx - 4))
            self.assertEqual(gy, max(0, by - 4))
            self.assertEqual(gx + gw, min(256, bx + bw + 4))
            self.assertEqual(gy + gh, min(256, by + bh + 4))

    def test_npz_schema_and_edge_cases(self) -> None:
        # Check targeted edge cases + full existence
        for npz_rel in self.df["npz_path"]:
            self.assertTrue(Path(npz_rel).exists(), f"Missing {npz_rel}")

        edge_ids = [
            "busi_benign_004",      # RGBA mask_1
            "busi_benign_054",      # RGBA mask_1
            "busi_benign_195",      # 3 masks union
            "busi_malignant_053",   # malignant multi-mask
            "busi_normal_001",      # zero mask
            "breast_case010",       # alpha=75 tumor mask
            "breast_case140",       # 4 _other* masks
            "breast_case045",       # excluded normal
        ]
        for sid in edge_ids:
            with np.load(PROCESSED_DIR / f"{sid}.npz") as data:
                self.assertEqual(set(data.files), EXPECTED_NPZ_KEYS)
                self.assertEqual(data["img_raw_u8"].shape, (256, 256))
                self.assertEqual(data["img_raw_u8"].dtype, np.uint8)
                self.assertEqual(data["gt_mask_u8"].shape, (256, 256))
                self.assertEqual(data["gt_mask_u8"].dtype, np.uint8)
                self.assertTrue(set(np.unique(data["gt_mask_u8"]).tolist()).issubset({0, 1}))
                self.assertTrue(set(np.unique(data["other_mask_u8"]).tolist()).issubset({0, 1}))
                if sid in ("busi_normal_001", "breast_case045"):
                    self.assertEqual(int(data["gt_mask_u8"].sum()), 0)
                else:
                    self.assertGreater(int(data["gt_mask_u8"].sum()), 0)
                if sid == "breast_case140":
                    self.assertGreater(int(data["other_mask_u8"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
