"""Stage 1: Read-only zip ingestion, pHash deduplication & stratified 5-fold split.

Implements Algorithm 1 (Stage 1 portion) for BimbaKaaval (BCSE403L):
- Streams BUSI and BrEaST directly from ``data/raw/*.zip`` without mutating ``data/raw/``.
- Joins BrEaST clinical labels from ``BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx``
  when present; degrades gracefully with a warning if absent.
- Normalizes RGBA borders onto black before RGB->L conversion and reads masks from
  RGB/binary values (never alpha, avoiding BrEaST ``case010_tumor.png`` alpha=75).
- Unions BUSI multi-mask cases (logical OR) and resizes images with ``INTER_CUBIC``
  and binary masks with ``INTER_NEAREST`` to ``256x256``.
- Clusters BUSI near-duplicates via 64-bit DCT pHash union-find (``d <= T_dup``);
  drops ALL members of cross-class colliding clusters and retains the lowest numeric
  ID for same-class clusters.
- Emits ``data/processed/<scan_id>.npz``, ``data/splits/manifest.csv``, and audit figures
  under ``outputs/figures/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

IMG_SIZE = 256
NORMAL_ROI_XYWH = (64, 64, 128, 128)
CLASS_TO_3 = {"normal": 0, "benign": 1, "malignant": 2}
CLASS_TO_2 = {"benign": 0, "malignant": 1}

BUSI_RE = re.compile(
    r"^(benign|malignant|normal)\s*\((\d+)\)(_mask(?:_(\d+))?)?\.png$",
    re.IGNORECASE,
)
BREAST_CASE_RE = re.compile(r"^(case(\d+))(?:_(tumor|other\d*))?\.png$", re.IGNORECASE)

# Okabe-Ito publication palette (Design.md)
COLOR_PRIMARY = "#0072B2"
COLOR_ALERT = "#D55E00"
COLOR_BASE = "#009E73"
COLOR_WARN = "#E69F00"
COLOR_NEUTRAL = "#6B7280"
COLOR_ACCENT = "#CC79A7"


def composite_rgba_on_black(pil_img: Image.Image) -> Image.Image:
    """Convert PIL image to RGB, compositing RGBA alpha over solid black."""
    if pil_img.mode == "RGBA":
        bg = Image.new("RGBA", pil_img.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, pil_img).convert("RGB")
    if pil_img.mode == "RGB":
        return pil_img
    return pil_img.convert("RGB")


def has_color_difference(rgb_arr: np.ndarray) -> bool:
    """Return True if any pixel has R != G or G != B."""
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] < 3:
        return False
    return bool(
        not (
            np.array_equal(rgb_arr[..., 0], rgb_arr[..., 1])
            and np.array_equal(rgb_arr[..., 1], rgb_arr[..., 2])
        )
    )


def decode_image_to_gray(raw_bytes: bytes) -> tuple[np.ndarray, str, bool, tuple[int, int]]:
    """Decode PNG bytes into grayscale uint8 array + diagnostics."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        orig_mode = im.mode
        rgb_im = composite_rgba_on_black(im)
        rgb_arr = np.asarray(rgb_im, dtype=np.uint8)
        color_flag = has_color_difference(rgb_arr)
        gray_im = rgb_im.convert("L")
        gray_arr = np.asarray(gray_im, dtype=np.uint8)
    return gray_arr, orig_mode, color_flag, (gray_arr.shape[0], gray_arr.shape[1])


def decode_mask_to_binary(raw_bytes: bytes, source_hint: str) -> np.ndarray:
    """Decode binary mask from PNG bytes ignoring alpha channel quirks.

    - Mode '1': boolean pixel values.
    - Mode 'L': pixel > 127.
    - Mode 'RGB'/'RGBA': red channel > 127 (all verified BUSI/BrEaST masks have
      equal RGB channels in {0, 255}, while BrEaST case010_tumor.png has alpha=75).
    """
    with Image.open(io.BytesIO(raw_bytes)) as mim:
        if mim.mode == "1":
            arr = np.asarray(mim, dtype=np.uint8)
            return (arr > 0).astype(np.uint8)
        if mim.mode == "L":
            arr = np.asarray(mim, dtype=np.uint8)
            return (arr > 127).astype(np.uint8)
        if mim.mode in ("RGB", "RGBA"):
            arr = np.asarray(mim, dtype=np.uint8)
            r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
            if not (np.array_equal(r, g) and np.array_equal(g, b)):
                raise ValueError(f"Non-grayscale mask RGB channels in {source_hint}")
            return (r > 127).astype(np.uint8)
        arr = np.asarray(mim.convert("L"), dtype=np.uint8)
        return (arr > 127).astype(np.uint8)


def resize_image_and_mask(
    gray_orig: np.ndarray, mask_orig: np.ndarray | None, size: int = IMG_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Resize grayscale image via INTER_CUBIC and binary mask via INTER_NEAREST."""
    img_256 = cv2.resize(gray_orig, (size, size), interpolation=cv2.INTER_CUBIC)
    if mask_orig is None:
        mask_256 = np.zeros((size, size), dtype=np.uint8)
    else:
        mask_256 = cv2.resize(mask_orig.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        mask_256 = (mask_256 > 0).astype(np.uint8)
    return img_256.astype(np.uint8), mask_256


def compute_tight_bbox(mask_u8: np.ndarray) -> tuple[int, int, int, int]:
    """Compute tight (x, y, w, h) bounding box for non-zero pixels."""
    ys, xs = np.nonzero(mask_u8 > 0)
    if xs.size == 0:
        return (-1, -1, -1, -1)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return (x1, y1, x2 - x1 + 1, y2 - y1 + 1)


def compute_guard_bbox(
    bbox_xywh: tuple[int, int, int, int], margin: int, size: int = IMG_SIZE
) -> tuple[int, int, int, int]:
    """Corner-clamped guard bounding box (Algorithm 2 fix)."""
    x, y, w, h = bbox_xywh
    if w <= 0 or h <= 0:
        return (-1, -1, -1, -1)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(size, x + w + margin)
    y2 = min(size, y + h + margin)
    return (x1, y1, x2 - x1, y2 - y1)


def phash_distance(hex_a: str, hex_b: str) -> int:
    """Hamming distance between two 64-bit hex pHash strings."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def cluster_phash_records(records: list[dict[str, Any]], t_dup: int) -> dict[str, Any]:
    """Cluster BUSI records with Hamming distance <= t_dup using union-find.

    Policy:
    - Same-class clusters: keep deterministic lowest numeric index; drop others.
    - Cross-class clusters: drop ALL members (exclude_reason='phash_class_conflict').
    """
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes_int = [int(r["phash_64"], 16) for r in records]
    for i in range(n):
        hi = hashes_int[i]
        for j in range(i + 1, n):
            if (hi ^ hashes_int[j]).bit_count() <= t_dup:
                union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    group_id = 0
    conflict_clusters: list[list[dict[str, Any]]] = []
    stats = {
        "t_dup": t_dup,
        "total_clusters": len(comps),
        "conflict_clusters": 0,
        "dropped_conflict": 0,
        "dropped_same_class": 0,
        "dropped_exact_same_class": 0,
    }

    # Sort components deterministically by lowest member scan_id
    ordered_comps = sorted(comps.values(), key=lambda idxs: records[idxs[0]]["scan_id"])
    for idxs in ordered_comps:
        if len(idxs) == 1:
            rec = records[idxs[0]]
            rec["dup_group_id"] = -1
            rec["dup_conflict_class"] = False
            rec["keep_for_eval"] = True
            rec["exclude_reason"] = ""
            continue

        gid = group_id
        group_id += 1
        members = [records[i] for i in idxs]
        classes = {m["orig_class"] for m in members}
        if len(classes) > 1:
            stats["conflict_clusters"] += 1
            stats["dropped_conflict"] += len(members)
            for m in members:
                m["dup_group_id"] = gid
                m["dup_conflict_class"] = True
                m["keep_for_eval"] = False
                m["exclude_reason"] = "phash_class_conflict"
            conflict_clusters.append(sorted(members, key=lambda m: m["scan_id"]))
        else:
            # Deterministic representative: lowest (orig_idx, scan_id)
            members_sorted = sorted(members, key=lambda m: (m["_orig_idx"], m["scan_id"]))
            rep = members_sorted[0]
            rep["dup_group_id"] = gid
            rep["dup_conflict_class"] = False
            rep["keep_for_eval"] = True
            rep["exclude_reason"] = ""
            for m in members_sorted[1:]:
                m["dup_group_id"] = gid
                m["dup_conflict_class"] = False
                m["keep_for_eval"] = False
                if m["sha256"] == rep["sha256"]:
                    m["exclude_reason"] = "exact_dup"
                    stats["dropped_exact_same_class"] += 1
                else:
                    m["exclude_reason"] = "phash_dup"
                stats["dropped_same_class"] += 1

    return {"stats": stats, "conflict_clusters": conflict_clusters}


def simulate_tdup_curve(records: list[dict[str, Any]], thresholds: list[int]) -> list[dict[str, int]]:
    """Compute retained & conflict counts across candidate T_dup thresholds."""
    hashes_int = [int(r["phash_64"], 16) for r in records]
    classes = [r["orig_class"] for r in records]
    n = len(records)
    results = []
    for thr in thresholds:
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            hi = hashes_int[i]
            for j in range(i + 1, n):
                if (hi ^ hashes_int[j]).bit_count() <= thr:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        comps: dict[int, list[int]] = defaultdict(list)
        for i in range(n):
            comps[find(i)].append(i)

        kept = 0
        conflict_comps = 0
        dropped_conflict = 0
        for idxs in comps.values():
            cls_set = {classes[i] for i in idxs}
            if len(cls_set) > 1:
                conflict_comps += 1
                dropped_conflict += len(idxs)
            else:
                kept += 1
        results.append(
            {
                "t_dup": thr,
                "kept": kept,
                "conflict_clusters": conflict_comps,
                "dropped_conflict": dropped_conflict,
            }
        )
    return results


def ingest_busi(
    zip_path: Path, processed_dir: Path, guard_margin: int, t_dup: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any], list[list[dict[str, Any]]]]:
    """Ingest BUSI zip read-only, deduplicate, and assign stratified 5-fold CV."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing BUSI zip archive: {zip_path}")

    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = sorted(n for n in zf.namelist() if not n.endswith("/"))
        img_entries: dict[tuple[str, int], str] = {}
        mask_entries: dict[tuple[str, int], list[str]] = defaultdict(list)

        for entry in entries:
            bn = Path(entry).name
            m = BUSI_RE.match(bn)
            if not m:
                raise ValueError(f"Unexpected entry in BUSI zip: {entry}")
            cls_name, idx_str, mask_part, _ = m.groups()
            key = (cls_name.lower(), int(idx_str))
            if mask_part:
                mask_entries[key].append(entry)
            else:
                img_entries[key] = entry

        missing_masks = sorted(set(img_entries.keys()) - set(mask_entries.keys()))
        orphan_masks = sorted(set(mask_entries.keys()) - set(img_entries.keys()))
        if missing_masks or orphan_masks:
            raise ValueError(
                f"BUSI image/mask mismatch: missing_masks={missing_masks[:5]}, orphan_masks={orphan_masks[:5]}"
            )

        for key in tqdm(sorted(img_entries.keys()), desc="BUSI ingest", unit="scan"):
            cls_name, idx_num = key
            ipath = img_entries[key]
            mpaths = sorted(mask_entries[key])
            raw_img_bytes = zf.read(ipath)
            sha256_hex = hashlib.sha256(raw_img_bytes).hexdigest()

            gray_orig, img_mode, has_color, (orig_h, orig_w) = decode_image_to_gray(raw_img_bytes)
            phash_hex = str(imagehash.phash(Image.fromarray(gray_orig), hash_size=8))

            is_normal = cls_name == "normal"
            if is_normal:
                union_mask_orig = np.zeros((orig_h, orig_w), dtype=np.uint8)
                for mp in mpaths:
                    m_bin = decode_mask_to_binary(zf.read(mp), mp)
                    if m_bin.shape != (orig_h, orig_w):
                        raise ValueError(f"Size mismatch between {ipath} and {mp}")
                    if int(m_bin.sum()) > 0:
                        raise ValueError(f"Expected empty mask for Normal scan: {mp}")
                img_256, gt_mask_256 = resize_image_and_mask(gray_orig, None, IMG_SIZE)
                gt_bbox = NORMAL_ROI_XYWH
            else:
                union_mask_orig = np.zeros((orig_h, orig_w), dtype=np.uint8)
                for mp in mpaths:
                    m_bin = decode_mask_to_binary(zf.read(mp), mp)
                    if m_bin.shape != (orig_h, orig_w):
                        raise ValueError(f"Size mismatch between {ipath} and {mp}")
                    union_mask_orig |= m_bin
                img_256, gt_mask_256 = resize_image_and_mask(gray_orig, union_mask_orig, IMG_SIZE)
                if int(gt_mask_256.sum()) == 0:
                    raise ValueError(f"Empty GT mask after resize for lesion scan: {ipath}")
                gt_bbox = compute_tight_bbox(gt_mask_256)

            guard_bbox = compute_guard_bbox(gt_bbox, guard_margin, IMG_SIZE)
            other_mask_256 = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            scan_id = f"busi_{cls_name}_{idx_num:03d}"
            npz_rel = Path("data") / "processed" / f"{scan_id}.npz"
            npz_abs = processed_dir / f"{scan_id}.npz"

            np.savez_compressed(
                npz_abs,
                img_raw_u8=img_256,
                gt_mask_u8=gt_mask_256,
                other_mask_u8=other_mask_256,
                orig_hw=np.array([orig_h, orig_w], dtype=np.int32),
                gt_bbox_xywh=np.array(gt_bbox, dtype=np.int32),
                gt_guard_xywh=np.array(guard_bbox, dtype=np.int32),
            )

            gt_area_px = int(gt_mask_256.sum())
            bbox_area_frac = float((gt_bbox[2] * gt_bbox[3]) / (IMG_SIZE * IMG_SIZE))
            guard_area_frac = float((guard_bbox[2] * guard_bbox[3]) / (IMG_SIZE * IMG_SIZE))

            records.append(
                {
                    "_orig_idx": idx_num,
                    "scan_id": scan_id,
                    "dataset": "BUSI",
                    "split_role": "cv",
                    "orig_class": cls_name,
                    "label_3class": CLASS_TO_3[cls_name],
                    "label_2class": CLASS_TO_2.get(cls_name, -1),
                    "is_normal": is_normal,
                    "image_zip_path": ipath,
                    "mask_zip_paths": ";".join(mpaths),
                    "npz_path": npz_rel.as_posix(),
                    "orig_h": orig_h,
                    "orig_w": orig_w,
                    "img_mode": img_mode,
                    "has_color_channels": has_color,
                    "n_raw_masks": len(mpaths),
                    "is_multi_mask": len(mpaths) > 1,
                    "n_other_masks": 0,
                    "sha256": sha256_hex,
                    "phash_64": phash_hex,
                    "dup_group_id": -1,
                    "dup_conflict_class": False,
                    "keep_for_eval": True,
                    "exclude_reason": "",
                    "fold": -1,
                    "gt_bbox_x": gt_bbox[0],
                    "gt_bbox_y": gt_bbox[1],
                    "gt_bbox_w": gt_bbox[2],
                    "gt_bbox_h": gt_bbox[3],
                    "guard_bbox_x": guard_bbox[0],
                    "guard_bbox_y": guard_bbox[1],
                    "guard_bbox_w": guard_bbox[2],
                    "guard_bbox_h": guard_bbox[3],
                    "gt_mask_area_px": gt_area_px,
                    "gt_bbox_area_frac": round(bbox_area_frac, 6),
                    "nroi_area_frac": round(1.0 - guard_area_frac, 6),
                    "pixel_size": np.nan,
                    "birads": "",
                    "verification": "",
                }
            )

    dedup_res = cluster_phash_records(records, t_dup=t_dup)
    tdup_curve = simulate_tdup_curve(records, thresholds=[0, 1, 2, 3, 4, 5, 6])

    # Assign split_role='excluded' for dropped duplicates; stratified 5-fold CV for kept
    kept_indices = []
    for i, r in enumerate(records):
        if r["keep_for_eval"]:
            kept_indices.append(i)
        else:
            r["split_role"] = "excluded"
            r["fold"] = -1

    y_kept = np.array([records[i]["label_3class"] for i in kept_indices], dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_id, (_, val_pos) in enumerate(skf.split(np.zeros(len(kept_indices)), y_kept)):
        for p in val_pos:
            records[kept_indices[int(p)]]["fold"] = int(fold_id)

    fold_counts = Counter((r["fold"], r["orig_class"]) for r in records if r["keep_for_eval"])
    busi_summary = {
        "raw_total": len(records),
        "raw_by_class": dict(sorted(Counter(r["orig_class"] for r in records).items())),
        "multi_mask_count": sum(1 for r in records if r["is_multi_mask"]),
        "dedup": dedup_res["stats"],
        "kept_total": len(kept_indices),
        "kept_by_class": dict(sorted(Counter(r["orig_class"] for r in records if r["keep_for_eval"]).items())),
        "tdup_curve": tdup_curve,
        "folds": {
            f"fold_{f}": {c: int(fold_counts.get((f, c), 0)) for c in ("normal", "benign", "malignant")}
            for f in range(5)
        },
    }
    return records, busi_summary, dedup_res["conflict_clusters"]


def load_breast_metadata(xlsx_path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    """Load BrEaST clinical metadata indexed by Image_filename if spreadsheet exists."""
    if not xlsx_path.exists():
        return {}, False
    df = pd.read_excel(xlsx_path, sheet_name="BrEaST-Lesions-USG clinical dat")
    required = {"CaseID", "Image_filename", "Mask_tumor_filename", "Mask_other_filename", "Classification"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"BrEaST spreadsheet missing columns: {sorted(missing)}")
    if df["Image_filename"].duplicated().any():
        raise ValueError("Duplicate Image_filename entries found in BrEaST spreadsheet")

    meta: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        img_fn = str(row["Image_filename"]).strip()
        meta[img_fn] = {
            "case_id": int(row["CaseID"]),
            "classification": str(row["Classification"]).strip().lower(),
            "mask_tumor_fn": "" if pd.isna(row["Mask_tumor_filename"]) else str(row["Mask_tumor_filename"]).strip(),
            "mask_other_fn": "" if pd.isna(row["Mask_other_filename"]) else str(row["Mask_other_filename"]).strip(),
            "pixel_size": float(row["Pixel_size"]) if "Pixel_size" in df.columns and pd.notna(row["Pixel_size"]) else np.nan,
            "birads": "" if "BIRADS" not in df.columns or pd.isna(row["BIRADS"]) else str(row["BIRADS"]).strip(),
            "verification": (
                "" if "Verification" not in df.columns or pd.isna(row["Verification"]) else str(row["Verification"]).strip()
            ),
        }
    return meta, True


def ingest_breast(
    zip_path: Path, xlsx_path: Path, processed_dir: Path, guard_margin: int
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """Ingest BrEaST zip read-only and join clinical metadata spreadsheet if present."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing BrEaST zip archive: {zip_path}")

    warnings: list[str] = []
    meta, has_xlsx = load_breast_metadata(xlsx_path)
    if not has_xlsx:
        warnings.append(
            f"BrEaST clinical spreadsheet not found at {xlsx_path.as_posix()}; "
            "labels left as 'unknown' (-1) until spreadsheet is added."
        )

    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = sorted(n for n in zf.namelist() if not n.endswith("/") and n.lower().endswith(".png"))
        cases: dict[str, dict[str, Any]] = defaultdict(lambda: {"image": None, "tumor": None, "others": []})

        for entry in entries:
            bn = Path(entry).name
            m = BREAST_CASE_RE.match(bn)
            if not m:
                raise ValueError(f"Unexpected entry in BrEaST zip: {entry}")
            case_key, _, suffix = m.groups()
            case_key = case_key.lower()
            if suffix is None:
                cases[case_key]["image"] = entry
            elif suffix.lower() == "tumor":
                cases[case_key]["tumor"] = entry
            else:
                cases[case_key]["others"].append(entry)

        if has_xlsx and len(meta) != len(cases):
            raise ValueError(f"BrEaST metadata count ({len(meta)}) != zip cases ({len(cases)})")

        for case_key in tqdm(sorted(cases.keys()), desc="BrEaST ingest", unit="scan"):
            cinfo = cases[case_key]
            ipath = cinfo["image"]
            tpath = cinfo["tumor"]
            opaths = sorted(cinfo["others"])
            if ipath is None:
                raise ValueError(f"Missing base image for BrEaST {case_key}")

            img_fn = Path(ipath).name
            row_meta = meta.get(img_fn) if has_xlsx else None
            if has_xlsx and row_meta is None:
                raise ValueError(f"Missing metadata row for BrEaST image {img_fn}")

            if has_xlsx:
                orig_class = row_meta["classification"]
                expected_tumor = row_meta["mask_tumor_fn"]
                actual_tumor = Path(tpath).name if tpath else ""
                if expected_tumor != actual_tumor:
                    raise ValueError(
                        f"BrEaST tumor mask mismatch for {img_fn}: xlsx='{expected_tumor}' vs zip='{actual_tumor}'"
                    )
                expected_others = sorted(
                    p.strip() for p in row_meta["mask_other_fn"].split("&") if p.strip()
                )
                actual_others = sorted(Path(p).name for p in opaths)
                if expected_others != actual_others:
                    raise ValueError(
                        f"BrEaST other mask mismatch for {img_fn}: xlsx={expected_others} vs zip={actual_others}"
                    )
            else:
                orig_class = "normal" if tpath is None else "unknown"

            is_normal = (tpath is None) or (orig_class == "normal")
            raw_img_bytes = zf.read(ipath)
            sha256_hex = hashlib.sha256(raw_img_bytes).hexdigest()
            gray_orig, img_mode, has_color, (orig_h, orig_w) = decode_image_to_gray(raw_img_bytes)
            phash_hex = str(imagehash.phash(Image.fromarray(gray_orig), hash_size=8))

            other_union_orig = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for op in opaths:
                obin = decode_mask_to_binary(zf.read(op), op)
                if obin.shape != (orig_h, orig_w):
                    raise ValueError(f"Size mismatch between {ipath} and {op}")
                other_union_orig |= obin
            other_mask_256 = cv2.resize(
                other_union_orig, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST
            )
            other_mask_256 = (other_mask_256 > 0).astype(np.uint8)

            if tpath is None:
                img_256, gt_mask_256 = resize_image_and_mask(gray_orig, None, IMG_SIZE)
                gt_bbox = (-1, -1, -1, -1)
                guard_bbox = (-1, -1, -1, -1)
                split_role = "excluded"
                keep_for_eval = False
                exclude_reason = "breast_normal_no_tumor"
                label_3 = -1
                label_2 = -1
                nroi_frac = np.nan
                bbox_area_frac = np.nan
            else:
                t_bin = decode_mask_to_binary(zf.read(tpath), tpath)
                if t_bin.shape != (orig_h, orig_w):
                    raise ValueError(f"Size mismatch between {ipath} and {tpath}")
                img_256, gt_mask_256 = resize_image_and_mask(gray_orig, t_bin, IMG_SIZE)
                if int(gt_mask_256.sum()) == 0:
                    raise ValueError(f"Empty tumor mask after resize for BrEaST scan: {ipath}")
                gt_bbox = compute_tight_bbox(gt_mask_256)
                guard_bbox = compute_guard_bbox(gt_bbox, guard_margin, IMG_SIZE)
                split_role = "external_test"
                keep_for_eval = True
                exclude_reason = ""
                label_3 = CLASS_TO_3.get(orig_class, -1)
                label_2 = CLASS_TO_2.get(orig_class, -1)
                bbox_area_frac = round(float((gt_bbox[2] * gt_bbox[3]) / (IMG_SIZE * IMG_SIZE)), 6)
                nroi_frac = round(1.0 - float((guard_bbox[2] * guard_bbox[3]) / (IMG_SIZE * IMG_SIZE)), 6)

            scan_id = f"breast_{case_key}"
            npz_rel = Path("data") / "processed" / f"{scan_id}.npz"
            npz_abs = processed_dir / f"{scan_id}.npz"

            np.savez_compressed(
                npz_abs,
                img_raw_u8=img_256,
                gt_mask_u8=gt_mask_256,
                other_mask_u8=other_mask_256,
                orig_hw=np.array([orig_h, orig_w], dtype=np.int32),
                gt_bbox_xywh=np.array(gt_bbox, dtype=np.int32),
                gt_guard_xywh=np.array(guard_bbox, dtype=np.int32),
            )

            mask_paths_all = ([tpath] if tpath else []) + opaths
            records.append(
                {
                    "_orig_idx": int(case_key.replace("case", "")),
                    "scan_id": scan_id,
                    "dataset": "BrEaST",
                    "split_role": split_role,
                    "orig_class": orig_class,
                    "label_3class": label_3,
                    "label_2class": label_2,
                    "is_normal": is_normal,
                    "image_zip_path": ipath,
                    "mask_zip_paths": ";".join(mask_paths_all),
                    "npz_path": npz_rel.as_posix(),
                    "orig_h": orig_h,
                    "orig_w": orig_w,
                    "img_mode": img_mode,
                    "has_color_channels": has_color,
                    "n_raw_masks": 1 if tpath else 0,
                    "is_multi_mask": False,
                    "n_other_masks": len(opaths),
                    "sha256": sha256_hex,
                    "phash_64": phash_hex,
                    "dup_group_id": -1,
                    "dup_conflict_class": False,
                    "keep_for_eval": keep_for_eval,
                    "exclude_reason": exclude_reason,
                    "fold": -1,
                    "gt_bbox_x": gt_bbox[0],
                    "gt_bbox_y": gt_bbox[1],
                    "gt_bbox_w": gt_bbox[2],
                    "gt_bbox_h": gt_bbox[3],
                    "guard_bbox_x": guard_bbox[0],
                    "guard_bbox_y": guard_bbox[1],
                    "guard_bbox_w": guard_bbox[2],
                    "guard_bbox_h": guard_bbox[3],
                    "gt_mask_area_px": int(gt_mask_256.sum()),
                    "gt_bbox_area_frac": bbox_area_frac,
                    "nroi_area_frac": nroi_frac,
                    "pixel_size": row_meta["pixel_size"] if row_meta else np.nan,
                    "birads": row_meta["birads"] if row_meta else "",
                    "verification": row_meta["verification"] if row_meta else "",
                }
            )

    summary = {
        "has_xlsx": has_xlsx,
        "raw_total": len(records),
        "raw_by_class": dict(sorted(Counter(r["orig_class"] for r in records).items())),
        "kept_external_total": sum(1 for r in records if r["keep_for_eval"]),
        "kept_by_class": dict(sorted(Counter(r["orig_class"] for r in records if r["keep_for_eval"]).items())),
        "excluded_normal": sum(1 for r in records if r["exclude_reason"] == "breast_normal_no_tumor"),
        "cases_with_other_masks": sum(1 for r in records if r["n_other_masks"] > 0),
    }
    return records, summary, warnings


def check_cross_dataset_phash(
    busi_records: list[dict[str, Any]], breast_records: list[dict[str, Any]], t_dup: int
) -> list[dict[str, Any]]:
    """Check if any BUSI scan collides with any BrEaST scan under T_dup."""
    busi_h = [(r["scan_id"], int(r["phash_64"], 16)) for r in busi_records]
    breast_h = [(r["scan_id"], int(r["phash_64"], 16)) for r in breast_records]
    hits = []
    for bid, bh in busi_h:
        for rid, rh in breast_h:
            d = (bh ^ rh).bit_count()
            if d <= t_dup:
                hits.append({"busi": bid, "breast": rid, "hamming": d})
    return hits


def plot_audit_figure(
    busi_summary: dict[str, Any], breast_summary: dict[str, Any], df: pd.DataFrame, out_path: Path
) -> None:
    """Create IEEE-styled 2x2 Stage 1 dedup & split audit figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#111827", "axes.linewidth": 0.8})

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # (a) Raw vs Retained counts
    ax = axes[0, 0]
    labels = ["BUSI\nNormal", "BUSI\nBenign", "BUSI\nMalignant", "BrEaST\nBenign", "BrEaST\nMalignant"]
    raw_vals = [
        busi_summary["raw_by_class"].get("normal", 0),
        busi_summary["raw_by_class"].get("benign", 0),
        busi_summary["raw_by_class"].get("malignant", 0),
        breast_summary["raw_by_class"].get("benign", 0),
        breast_summary["raw_by_class"].get("malignant", 0),
    ]
    kept_vals = [
        busi_summary["kept_by_class"].get("normal", 0),
        busi_summary["kept_by_class"].get("benign", 0),
        busi_summary["kept_by_class"].get("malignant", 0),
        breast_summary["kept_by_class"].get("benign", 0),
        breast_summary["kept_by_class"].get("malignant", 0),
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, raw_vals, w, color=COLOR_NEUTRAL, label="Raw")
    b2 = ax.bar(x + w / 2, kept_vals, w, color=COLOR_PRIMARY, label="Retained")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 7, f"{int(h)}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Scans", fontsize=8.5)
    ax.set_title("(a) Raw vs. Retained Counts", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(raw_vals) * 1.18)
    ax.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) T_dup sensitivity curve
    ax = axes[0, 1]
    curve = busi_summary["tdup_curve"]
    ts = [c["t_dup"] for c in curve]
    kept_c = [c["kept"] for c in curve]
    conf_c = [c["conflict_clusters"] for c in curve]
    t_sel = busi_summary["dedup"]["t_dup"]
    ax.plot(ts, kept_c, marker="o", color=COLOR_PRIMARY, linewidth=1.6, markersize=4.5, label="Retained BUSI")
    ax.axvline(t_sel, color=COLOR_ALERT, linestyle="--", linewidth=1.0, label=f"Selected T_dup={t_sel}")
    ax.set_xlabel("pHash Hamming Threshold (T_dup)", fontsize=8.5)
    ax.set_ylabel("Retained BUSI Scans", fontsize=8.5, color=COLOR_PRIMARY)
    ax.tick_params(axis="y", labelcolor=COLOR_PRIMARY, labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title("(b) BUSI Deduplication Sensitivity", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    ax2.plot(ts, conf_c, marker="s", color=COLOR_WARN, linewidth=1.3, markersize=4, linestyle=":", label="Conflict clusters")
    ax2.set_ylabel("Cross-Class Clusters", fontsize=8.5, color=COLOR_WARN)
    ax2.tick_params(axis="y", labelcolor=COLOR_WARN, labelsize=8)
    ax2.set_ylim(0, max(conf_c) + 2)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6.8, loc="center right", frameon=False)

    # (c) Stratified 5-fold distribution
    ax = axes[1, 0]
    folds = [f"F{f}" for f in range(5)]
    n_vals = np.array([busi_summary["folds"][f"fold_{f}"]["normal"] for f in range(5)])
    b_vals = np.array([busi_summary["folds"][f"fold_{f}"]["benign"] for f in range(5)])
    m_vals = np.array([busi_summary["folds"][f"fold_{f}"]["malignant"] for f in range(5)])
    fx = np.arange(5)
    ax.bar(fx, n_vals, color=COLOR_BASE, width=0.6, label="Normal")
    ax.bar(fx, b_vals, bottom=n_vals, color=COLOR_PRIMARY, width=0.6, label="Benign")
    ax.bar(fx, m_vals, bottom=n_vals + b_vals, color=COLOR_ALERT, width=0.6, label="Malignant")
    for i in range(5):
        tot = int(n_vals[i] + b_vals[i] + m_vals[i])
        ax.text(i, tot + 3, f"{tot}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(fx)
    ax.set_xticklabels(folds, fontsize=8)
    ax.set_ylabel("Scans per Fold", fontsize=8.5)
    ax.set_title("(c) BUSI Stratified 5-Fold CV Split", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, (n_vals + b_vals + m_vals).max() * 1.30)
    ax.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) GT bounding-box area fraction for kept lesion scans
    ax = axes[1, 1]
    busi_les = df[(df["dataset"] == "BUSI") & (df["keep_for_eval"]) & (~df["is_normal"])]["gt_bbox_area_frac"].dropna()
    breast_les = df[(df["dataset"] == "BrEaST") & (df["keep_for_eval"])]["gt_bbox_area_frac"].dropna()
    bins = np.linspace(0, 1.0, 21)
    ax.hist(busi_les, bins=bins, alpha=0.65, color=COLOR_PRIMARY, label=f"BUSI lesions (n={len(busi_les)})")
    ax.hist(breast_les, bins=bins, alpha=0.65, color=COLOR_ACCENT, label=f"BrEaST lesions (n={len(breast_les)})")
    ax.set_xlabel("GT Tight Bounding-Box Area Fraction", fontsize=8.5)
    ax.set_ylabel("Scan Count", fontsize=8.5)
    ax.set_title("(d) Lesion BBox Coverage on 256×256 Grid", fontsize=9.5, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.2, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def plot_conflict_clusters(
    conflict_clusters: list[list[dict[str, Any]]], processed_dir: Path, out_path: Path
) -> None:
    """Plot visual spot-check grid of all BUSI cross-class duplicate conflict clusters."""
    if not conflict_clusters:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(conflict_clusters)
    n_cols = max(len(c) for c in conflict_clusters)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.0 * n_rows), dpi=200, squeeze=False)
    fig.patch.set_facecolor("#FFFFFF")

    for r_idx, cluster in enumerate(conflict_clusters):
        gid = cluster[0]["dup_group_id"]
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            if c_idx < len(cluster):
                rec = cluster[c_idx]
                with np.load(processed_dir / f"{rec['scan_id']}.npz") as data:
                    img = data["img_raw_u8"]
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                d_str = ""
                if c_idx > 0:
                    d_val = phash_distance(cluster[0]["phash_64"], rec["phash_64"])
                    d_str = f" (d={d_val})"
                ax.set_title(f"G{gid}: {rec['scan_id']}{d_str}", fontsize=7.5, color=COLOR_ALERT)

    fig.suptitle(
        f"BUSI Cross-Class pHash Conflict Clusters (All {sum(len(c) for c in conflict_clusters)} Scans Dropped)",
        fontsize=10,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BimbaKaaval Stage 1: ingest, dedup & 5-fold split.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--t-dup", type=int, default=4, help="64-bit pHash Hamming distance threshold (default: 4)")
    parser.add_argument("--guard-margin", type=int, default=4, help="ROI guard margin in pixels (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for StratifiedKFold (default: 42)")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating audit figures")
    parser.add_argument("--json-summary", action="store_true", help="Print structured JSON summary to stdout")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.t_dup < 0 or args.guard_margin < 0:
        print("Error: --t-dup and --guard-margin must be >= 0", file=sys.stderr)
        return 2

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.outputs_dir / "figures"

    busi_zip = args.raw_dir / "kaggle_BUSI_dataset.zip"
    breast_zip = args.raw_dir / "BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip"
    breast_xlsx = args.raw_dir / "BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx"

    try:
        busi_records, busi_summary, conflict_clusters = ingest_busi(
            zip_path=busi_zip,
            processed_dir=args.processed_dir,
            guard_margin=args.guard_margin,
            t_dup=args.t_dup,
            seed=args.seed,
        )
        breast_records, breast_summary, warnings = ingest_breast(
            zip_path=breast_zip,
            xlsx_path=breast_xlsx,
            processed_dir=args.processed_dir,
            guard_margin=args.guard_margin,
        )
        cross_hits = check_cross_dataset_phash(busi_records, breast_records, t_dup=args.t_dup)
        if cross_hits:
            warnings.append(f"Found {len(cross_hits)} cross-dataset BUSI/BrEaST pHash pairs <= {args.t_dup}")

        all_records = busi_records + breast_records
        for r in all_records:
            r.pop("_orig_idx", None)

        columns = [
            "scan_id",
            "dataset",
            "split_role",
            "orig_class",
            "label_3class",
            "label_2class",
            "is_normal",
            "image_zip_path",
            "mask_zip_paths",
            "npz_path",
            "orig_h",
            "orig_w",
            "img_mode",
            "has_color_channels",
            "n_raw_masks",
            "is_multi_mask",
            "n_other_masks",
            "sha256",
            "phash_64",
            "dup_group_id",
            "dup_conflict_class",
            "keep_for_eval",
            "exclude_reason",
            "fold",
            "gt_bbox_x",
            "gt_bbox_y",
            "gt_bbox_w",
            "gt_bbox_h",
            "guard_bbox_x",
            "guard_bbox_y",
            "guard_bbox_w",
            "guard_bbox_h",
            "gt_mask_area_px",
            "gt_bbox_area_frac",
            "nroi_area_frac",
            "pixel_size",
            "birads",
            "verification",
        ]
        df = pd.DataFrame(all_records)[columns]
        manifest_path = args.splits_dir / "manifest.csv"
        df.to_csv(manifest_path, index=False)

        audit_fig = figures_dir / "stage1_dedup_audit.png"
        conflict_fig = figures_dir / "stage1_conflict_samples.png"
        if not args.skip_plots:
            plot_audit_figure(busi_summary, breast_summary, df, audit_fig)
            plot_conflict_clusters(conflict_clusters, args.processed_dir, conflict_fig)

        # Report top oversized GT bounding boxes for Stage 5 capacity awareness
        oversized = (
            df[(df["keep_for_eval"]) & (~df["is_normal"]) & (df["gt_bbox_area_frac"] > 0.65)][
                ["scan_id", "dataset", "orig_class", "is_multi_mask", "gt_bbox_area_frac", "nroi_area_frac"]
            ]
            .sort_values("gt_bbox_area_frac", ascending=False)
            .to_dict(orient="records")
        )

        # Top-border collision check (y_guard == 0)
        top_border_collisions = int(
            ((df["keep_for_eval"]) & (~df["is_normal"]) & (df["guard_bbox_y"] == 0)).sum()
        )

        summary = {
            "stage": "stage1_ingest",
            "status": "warning" if warnings else "ok",
            "exit_code": 0,
            "warnings": warnings,
            "error": None,
            "counts": {
                "manifest_rows": len(df),
                "busi": busi_summary,
                "breast": breast_summary,
                "cross_dataset_phash_hits": cross_hits,
                "oversized_gt_bbox_gt_65pct": oversized,
                "top_border_guard_collisions": top_border_collisions,
            },
            "artifacts": {
                "manifest_csv": manifest_path.as_posix(),
                "processed_dir": args.processed_dir.as_posix(),
                "audit_figure": audit_fig.as_posix() if not args.skip_plots else None,
                "conflict_figure": conflict_fig.as_posix() if (not args.skip_plots and conflict_clusters) else None,
            },
        }
        summary_path = args.outputs_dir / "stage1_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if args.json_summary:
            print(json.dumps(summary, indent=2))
        else:
            print("=== Stage 1 Ingest Complete ===")
            print(f"Manifest: {manifest_path} ({len(df)} rows)")
            print(
                f"BUSI: raw={busi_summary['raw_total']} {busi_summary['raw_by_class']} -> "
                f"kept={busi_summary['kept_total']} {busi_summary['kept_by_class']} "
                f"(T_dup={args.t_dup}, conflict_clusters={busi_summary['dedup']['conflict_clusters']}, "
                f"dropped_conflict={busi_summary['dedup']['dropped_conflict']}, "
                f"dropped_same={busi_summary['dedup']['dropped_same_class']})"
            )
            print(
                f"BrEaST: raw={breast_summary['raw_total']} {breast_summary['raw_by_class']} -> "
                f"external_test={breast_summary['kept_external_total']} {breast_summary['kept_by_class']} "
                f"(xlsx={'yes' if breast_summary['has_xlsx'] else 'NO'}, "
                f"excluded_normal={breast_summary['excluded_normal']})"
            )
            print(f"Cross-dataset pHash hits (<= {args.t_dup}): {len(cross_hits)}")
            print(f"Oversized GT bboxes (>65% frame): {len(oversized)}")
            print(f"Top-border guard collisions (guard_bbox_y==0): {top_border_collisions}")
            for w_msg in warnings:
                print(f"WARNING: {w_msg}")
            if not args.skip_plots:
                print(f"Figures saved: {audit_fig}, {conflict_fig}")
        return 0
    except Exception as exc:
        err_payload = {
            "stage": "stage1_ingest",
            "status": "error",
            "exit_code": 1,
            "warnings": [],
            "error": str(exc),
            "counts": {},
        }
        if args.json_summary:
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
