# Architecture — BimbaKaaval System Design & Internal Contracts

> Grounded in [BimbaKaaval_BCSE403L_Review1_Report_Final.docx](docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx) (Sections 3.1–3.5, Algorithms 1–4) and the actual `data/raw/*.zip` contents audited on 2026-12-22.

---

## 1. High-Level Architecture

```mermaid
flowchart LR
    RAW["data/raw/*.zip (read-only)"] --> S1["Stage 1: Ingest, pHash Dedup & 5-Fold Split"]
    XLSX["BrEaST Clinical XLSX (present, verified)"] -.-> S1
    S1 --> MAN["data/splits/manifest.csv"]
    S1 --> NPZ["data/processed/scan_id.npz (raw 256x256)"]
    NPZ --> S2["Stage 2: Despeckle-First Restore & Baselines"]
    S2 --> RES["Restored 256x256 + Exp 1/2 Metrics"]
    RES --> S3["Stage 3: Watershed & Guarded ROI (m=4 px)"]
    S3 --> ROI["M_ROI, M_NROI, B=(x,y,w,h)"]
    RES --> S4["Stage 4: Radiomic ML (XGBoost) & Whole-Image CNN"]
    ROI --> S4
    RES --> S5["Stage 5: 2-Level Haar DWT Watermark & Attacks"]
    ROI --> S5
    S5 --> WM["Watermarked I_wm + Tamper Quadrant Map"]
    WM --> S4
    S4 --> EVAL["Exp 3/4 Stats: 95% CI, TOST, McNemar"]
    WM --> EVAL
    EVAL --> OUT["outputs/ (tables, figures)"]
```

---

## 2. Core Request / Data Lifecycle

```mermaid
sequenceDiagram
    participant U as Researcher / CLI
    participant S1 as stage1_ingest.py
    participant S2 as stage2_restore.py
    participant S3 as stage3_segment.py
    participant S4 as stage4_cad.py
    participant S5 as stage5_watermark.py

    U->>S1: Run with --t-dup 4 --seed 42
    S1->>S1: Stream zips, composite RGBA, union multi-masks, resize 256x256
    S1->>S1: Compute SHA-256 + 64-bit pHash, union-find dedup, drop cross-class conflicts
    S1-->>U: Write data/processed/<scan_id>.npz + data/splits/manifest.csv
    U->>S2: Run restoration & Exp 1/2 order ablation
    S2-->>U: Write restored scans (Despeckle->CLAHE, CLAHE->Despeckle, Lee/Frost/SRAD) + ENL/EPI/CNR
    U->>S3: Run watershed + m=4 px guard box partitioning
    S3-->>U: Write Auto-ROI and GT-ROI masks + corner-clamped B_guard
    U->>S5: Embed Full-Image & Guarded-NROI watermarks + run attack suite
    S5-->>U: Emit I_wm, attacked scans, blind recovery BER/NC, 2x2 tamper TPR/FPR
    U->>S4: Evaluate XGBoost (texture vs texture+shape) & CNN on clean vs watermarked
    S4-->>U: Emit fold predictions, 95% CI, TOST (+/-2%, +/-3%), McNemar tables & figures
```

---

## 3. Data Model / State / Schema Contract

| Pattern / Table | Type | Bounds / TTL | Producer | Consumer |
|---|---|---|---|---|
| `data/raw/kaggle_BUSI_dataset.zip` | Zip (PNG) | Read-only immutable; 780 base images, 798 masks (1,578 PNGs) | External source | `stage1_ingest.py` |
| `data/raw/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip` | Zip (PNG) | Read-only immutable; 256 cases, 252 `_tumor`, 14 `_other*` (522 PNGs) | External source | `stage1_ingest.py` |
| `data/raw/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` | XLSX | 256 rows × 21 cols mapping `caseNNN` to benign (154) / malignant (98) / normal (4) | External TCIA download | `stage1_ingest.py` |
| `data/processed/<scan_id>.npz` | Compressed NumPy archive | 1,036 files (`57 MB` total); gitignored | `stage1_ingest.py` | `stage2_restore.py`, `stage3_segment.py`, `stage4_cad.py` |
| `data/splits/manifest.csv` | CSV table | 1,036 rows × 38 cols (780 BUSI + 256 BrEaST); persistent & auditable | `stage1_ingest.py` | Stages 2–5, statistical eval |
| `outputs/stage1_summary.json` | JSON report | Stage 1 run metrics, `T_dup` curve, oversized/border warnings | `stage1_ingest.py` | Audits / docs |
| `data/processed/restored/<scan_id>.npz` | Compressed NumPy archive | `871` files (`125 MB` total; keys: `img_despeckled_u8`, `img_final_u8`, `img_inv_clahe_first_u8`); gitignored | `stage2_restore.py` | Stages 3–5 |
| `outputs/tables/exp1_*.csv` | CSV tables | `exp1_despeckle_noref.csv` (21 rows), `exp1_despeckle_synthetic.csv` (21 rows), `exp1_per_scan_metrics.csv` | `stage2_restore.py` | Report / Exp 2 CAD |
| `outputs/stage2_summary.json` | JSON report | Stage 2 parameters, no-reference & synthetic L=8 summaries | `stage2_restore.py` | Audits / docs |
| `data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz` | Compressed NumPy archive | `871` unified handoff bundles (`217 MB`; matches teammate spec keys verbatim); gitignored | `stage3_segment.py` | `stage4_cad.py`, `stage5_watermark.py`, `attacks.py` |
| `outputs/tables/exp2_seg_dice.csv` | CSV table | `871` rows: Auto-ROI Dice/IoU vs GT-ROI, bboxes, NROI area fracs, top-border collisions, fallback flags | `stage3_segment.py` | Report / Stage 4–5 |
| `outputs/stage3_summary.json` | JSON report | Stage 3 parameters, BUSI/BrEaST/ALL Dice & IoU stats, NROI medians, collision counts | `stage3_segment.py` | Audits / docs |
| `outputs/attacks_smoke_summary.json` | JSON report | `16` Exp 4 attacks smoke-test PSNR vs clean & GT tampered quadrant flags | `attacks.py` | Audits / docs |
| `outputs/figures/*` | PNG / PDF plots | Publication figures (Stages 1–3 & Exp 4 attack grid generated; Stages 4–5 eval planned) | Stages 1–5 & eval | Report / IEEE paper |
| `outputs/checkpoints/*` *(planned)* | PyTorch `.pt` / XGBoost | Per-fold weights; gitignored | `stage4_cad.py` | Exp 3 eval |

### Per-Scan `.npz` Keys (`data/processed/<scan_id>.npz`)
| Key | Dtype | Shape | Contract |
|---|---|---|---|
| `img_raw_u8` | `uint8` | `(256, 256)` | Bicubic-resized grayscale `[0, 255]`; RGBA composited onto black `(0, 0, 0)` before luminance conversion |
| `gt_mask_u8` | `uint8` | `(256, 256)` | Binary `{0, 1}` resized with `INTER_NEAREST`; BUSI multi-mask union; BrEaST `_tumor` (`R > 127`); all `0` for Normal |
| `other_mask_u8` | `uint8` | `(256, 256)` | Binary `{0, 1}` union of BrEaST `_other*` masks (all `0` when absent) |
| `orig_hw` | `int32` | `(2,)` | Source `(height, width)` before resizing |
| `gt_bbox_xywh` | `int32` | `(4,)` | Tight `(x, y, w, h)` on `256×256`; `(64, 64, 128, 128)` for Normal; `(-1, -1, -1, -1)` for excluded BrEaST normal |
| `gt_guard_xywh` | `int32` | `(4,)` | Corner-clamped `m = 4 px` guard box `(x1, y1, x2 - x1, y2 - y1)` |

### Unified Handoff Bundle Keys (`data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz`)
Designed for direct drop-in handoff to Stages 4–5 (`docs/project-workload-handoff-specification.md`):
- Images (`float32`, `(256, 256)`, `[0.0, 1.0]`): `img_raw`, `img_despeckled`, `img_despeckle_first`, `img_clahe_first`
- Binary masks (`uint8`, `(256, 256)`, `{0, 1}`): `m_roi_auto`, `m_roi_gt`, `m_nroi_auto`, `m_nroi_gt`
- Bounding boxes (`int32`, `(4,)`, `(x, y, w, h)`): `bbox_auto`, `bbox_gt`, `guard_auto`, `guard_gt`

### Exp 4 Attack Engine Contract (`src/attacks.py`)
`apply_attack_suite(img_wm: uint8[256,256], bbox: (x,y,w,h), seed=42) -> dict[str, tuple[uint8[256,256], bool[4]]]`
- `16` deterministic attacks: `clean`, `jpeg_qf90/75/50` (strictly in-memory `cv2.imencode`/`imdecode`), `gauss_sigma_0.01/0.02/0.03`, `copymove_q1..q4`, `erase_q1..q4`, `combo_cm_q1_erase_q4`.
- Boolean quadrant flags ordered row-major `[Q1=TL, Q2=TR, Q3=BL, Q4=BR]`; tamper edits verified zero collateral drift into unflagged quadrants.

### Master Manifest Columns (`data/splits/manifest.csv`)
`scan_id`, `dataset`, `split_role` (`cv` | `external_test` | `excluded`), `orig_class`, `label_3class` (`0=normal, 1=benign, 2=malignant, -1=excluded/unknown`), `label_2class` (`0=benign, 1=malignant, -1=normal/excluded/unknown`), `is_normal`, `image_zip_path`, `mask_zip_paths`, `npz_path`, `orig_h`, `orig_w`, `img_mode`, `has_color_channels`, `n_raw_masks`, `is_multi_mask`, `n_other_masks`, `sha256`, `phash_64`, `dup_group_id`, `dup_conflict_class`, `keep_for_eval`, `exclude_reason`, `fold` (`0..4` or `-1`), `gt_bbox_x`, `gt_bbox_y`, `gt_bbox_w`, `gt_bbox_h`, `guard_bbox_x`, `guard_bbox_y`, `guard_bbox_w`, `guard_bbox_h`, `gt_mask_area_px`, `gt_bbox_area_frac`, `nroi_area_frac`, `pixel_size`, `birads`, `verification`.

---

## 4. Core Engine / Pipeline Contract

1. **Deduplication Invariant (Stage 1 — Algorithm 1):**
   - Hash each raw scan via 64-bit DCT pHash (`imagehash.phash`, `hash_size=8`) on grayscale image.
   - Cluster pairs with Hamming distance `≤ T_dup` (default `T_dup = 4`) via union-find.
   - Measured BUSI sensitivity (2026-12-22):
     - `T_dup = 0`: 735 kept (3 conflict clusters, 6 dropped; 39 same-class dropped)
     - `T_dup = 2`: 653 kept (7 conflict clusters, 16 dropped; 111 same-class dropped)
     - `T_dup = 4`: **619 kept** (`332` benign, `193` malignant, `94` normal; 8 conflict clusters, 18 dropped; 143 same-class dropped)
     - `T_dup = 6`: 598 kept (8 conflict clusters, 18 dropped; 164 same-class dropped — conflict count plateaus at 4)
   - **Conflict Policy:** Drop **all** members of any cross-class colliding cluster (prevents silent alphabetical bias toward `benign`). For same-class clusters, keep the deterministic lowest numeric ID.
2. **Multi-Mask Invariant (Stage 1):**
   - Union all BUSI lesion masks (`_mask`, `_mask_1`, `_mask_2`) with logical OR into a single binary `gt_mask_u8` (`17` cases: `16` benign, `1` malignant). Record `n_raw_masks`, `is_multi_mask`, and `gt_bbox_area_frac` so oversized unions are auditable.
3. **Despeckle-First Invariant (Stage 2 — Algorithm 1):**
   - Primary branch: `ln(I + ε) → 5×5 Wiener → 2D Haar DWT BayesShrink → IDWT → exp − ε → CLAHE (8×8)`.
   - Raw `img_raw_u8` stays untouched in Stage 1 `.npz` so Exp 1 (Lee, Frost, SRAD) and Exp 2 (`CLAHE → Despeckle`) always operate on identical un-restored inputs.
4. **Guard-Box Clamping Invariant (Stage 3 — Algorithm 2 Fix):**
   - Algorithm 2 line 10 in the report clamps `(w + 2m)` directly, which shifts edges when `x < m` or `y < m`. Implementation clamps corners instead:
     `x1 = max(0, x - m)`, `y1 = max(0, y - m)`, `x2 = min(256, x + w + m)`, `y2 = min(256, y + h + m)` with `m = 4 px` (matching 1 coefficient in `64×64` level-2 Haar sub-bands `LH2`/`HL2`).
5. **No Shape Leakage Invariant (Stage 4 — Algorithm 3):**
   - `3-Class` BUSI task: GLCM + rotation-invariant LBP only (zero geometric descriptors).
   - `2-Class` task (BUSI CV & BrEaST external test): GLCM + LBP + geometric descriptors.
   - Any SMOTE or scaler fitting occurs **strictly inside** each CV training fold.
6. **Blind Watermark Verification Invariant (Stage 5 — Algorithm 4):**
   - Sender packs 64-bit unpadded `(x, y, w, h, PatientID)` header with repetition coding into fixed top-border NROI coefficients of `LH2`/`HL2`, and embeds 64-bit `2×2` quadrant DCT pHash (`4 × 16` bits) in remaining guarded NROI `LH2`/`HL2`.
   - Receiver decodes `(x_rec, y_rec, w_rec, h_rec)` from the header without re-running watershed and flags each quadrant `Q_q` as `TAMPERED` when normalized Hamming distance `d_q > τ`.

---

## 5. Failure Modes & Degraded Operations Matrix

| Failure Scenario | System Response | Protection / Recovery Mechanism |
|---|---|---|
| **Missing BrEaST clinical `.xlsx`** | Log clear warning; set `orig_class='unknown'`, `label_2class=-1`, `split_role='external_test'`, still ingest images/masks & exclude 4 maskless normals. | Re-run `stage1_ingest.py` once `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` is placed in `data/raw/`. |
| **BUSI cross-class exact/near-duplicate** | Mark all cluster members `keep_for_eval=False`, `exclude_reason='phash_class_conflict'`. | Auditable via `dup_group_id` in `manifest.csv`; `--t-dup` tunable. |
| **Mixed mask modes & alpha=75 (`case010_tumor.png`)** | Extract BUSI `'1'` as bool and `'RGB'`/`'RGBA'` via RGB luminance `> 127`; extract BrEaST mask via `R > 127` (ignoring alpha channel). | Verified on all 798 BUSI masks and 266 BrEaST masks during audit. |
| **BrEaST RGBA image borders (`alpha ∈ {0,2,3,4,6,255}`)** | Composite RGBA over black `(0, 0, 0)` before RGB→L grayscale conversion. | Prevents transparent background pixels from retaining arbitrary RGB artifacts. |
| **Watershed produces empty / full-frame mask** | Fall back gracefully (log scan ID, record Dice vs GT-ROI) without crashing batch pipeline. | Separate Auto-ROI and GT-ROI evaluation tracks expose segmentation failures honestly. |
| **Oversized bounding box / top-border collision** | Flagged in `outputs/stage1_summary.json`: `4` retained scans have `gt_bbox_area_frac > 0.65` (`busi_malignant_164`: `0.727`, `busi_malignant_165`: `0.679`, `busi_benign_141`: `0.677`, `busi_malignant_031`: `0.667`) and `6` have `guard_bbox_y == 0`. | Explicit capacity & header-placement check in Stage 5 with logged count of skipped/flagged cases. |
| **Corrupted / unreadable image inside zip** | Fail loudly with file path inside zip and non-zero exit code; never silently skip. | Pre-flight integrity assertion against expected file counts. |
