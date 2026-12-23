*Instructions for AI Assistant (Antigravity): Always read this file at the start of a session and update it at the end of a session. Do not overwrite historical completed tasks, append to them.*

## 🧠 Current Status
- **Project Phase:** **Mayur's scope COMPLETE (Phases 1–4b: Stages 1–3 + Exp 4 Attack Engine)** → Ready for handoff to HariPrannav (Phase 5+: `stage4_cad.py`, `stage5_wm.py`, `stats_eval.py`)
- **Last Updated:** 2026-12-23

## ✅ Completed Tasks
- Initial repo scaffold & CPU-only PyTorch pinned in `requirements.txt` (commit `129520a`, `.venv` Python `3.14.4`).
- Read and extracted [BimbaKaaval_BCSE403L_Review1_Report_Final.docx](docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx) (note: actual filename is `*_Final.docx`, not `*_v2.docx`).
- Read-only audit of `data/raw/kaggle_BUSI_dataset.zip`: 780 base images (437 benign, 210 malignant, 133 normal), 798 masks, 1,578 PNGs, 17 multi-mask cases (16 benign incl. 3-mask `benign (195)`, 1 malignant `malignant (53)`), mixed mask modes (`663` mode `'1'`, `133` `'RGB'` normal, `2` `'RGBA'`), 16 non-grayscale RGB images, 0 size mismatches.
- Read-only audit of `data/raw/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip`: 256 cases (`case001`–`case256`), 522 PNGs, **0 non-PNG files** (clinical `.xlsx` missing!), 252 `_tumor` masks, 14 `_other*` masks across 7 cases, 4 maskless normal cases (`case045`, `case061`, `case209`, `case213`), all images `RGBA` (alpha in `{0,2,3,4,6,255}`, 163/256 with `R!=G` or `G!=B`), `case010_tumor.png` alpha=`75` (RGB strictly `{0,255}`).
- Duplicate & pHash simulation on BUSI: 1 exact SHA-256 cross-class duplicate (`benign (433)` == `malignant (145)`); union-find retained counts: `T_dup=0` → `735` (3 conflict comps), `T_dup=2` → `653` (7 conflict comps), `T_dup=4` → `619` (`332` benign, `193` malignant, `94` normal; 8 conflict comps / 18 dropped), `T_dup=6` → `598` (8 conflict comps — plateaued at 4).
- Locked Stage 1 design decisions: read directly from zips (leaving `data/raw/` untouched), `T_dup = 4` (configurable CLI flag), drop all members of cross-class colliding clusters, deterministic lowest-ID representative for same-class clusters, union BUSI multi-masks into single binary `gt_mask_u8`, corner-clamp `B_guard` (`m = 4 px`).
- Created full Prahari-style documentation suite: `PRD.md`, `Architecture.md`, `Design.md`, `RUNBOOK.md`, `README.md`, `Phases.md`, `Rules.md`, `Memory.md`, `DEVLOG.md`, `UPDATE_PROMPT.md` (skipped `<frontend-dir>/README.md` since CLI-only).
- Verified `data/raw/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` (`256 × 21`, `154` benign / `98` malignant / `4` normal, `7` `&`-delimited `Mask_other_filename` rows matching zip 100%, `0` duplicate filenames).
- Implemented and ran `src/stage1_ingest.py` (`--t-dup 4 --guard-margin 4 --seed 42`): emitted `1,036` compressed `.npz` archives (`57 MB`), `data/splits/manifest.csv`, `outputs/stage1_summary.json`, `outputs/figures/stage1_dedup_audit.png`, and `outputs/figures/stage1_conflict_samples.png`.
- Verified `tests/test_stage1_ingest.py`: **`6/6` tests passing in `2.315s`** (row counts, multi-masks, BrEaST labels/exclusions, zero cross-fold pHash leakage `d <= 4`, corner-clamped `B_guard`, `.npz` schema & edge cases).
- Visually inspected `stage1_conflict_samples.png` (all 8 conflict clusters / 18 dropped scans confirmed genuine duplicate images with conflicting labels) and fixed legend spacing in panel (c) of `stage1_dedup_audit.png`.
- Early Stage 5 risk logged: `4` retained lesion scans have `gt_bbox_area_frac > 0.65` (`busi_malignant_164`: `0.727`, `busi_malignant_165`: `0.679`, `busi_benign_141`: `0.677`, `busi_malignant_031`: `0.667`) and `6` have `guard_bbox_y == 0` (top-border header collision check needed in Stage 5).
- Pushed Stage 1 + documentation suite to `origin/main` (commit `7d4e2c5`, excluded `data/raw/`, `data/processed/`, and `*:Zone.Identifier`).
- Implemented and ran `src/stage2_restore.py` (`--seed 42 --synth-per-group 20`): generated `871` restored `.npz` shards (`125 MB` under `data/processed/restored/`), `outputs/tables/exp1_despeckle_noref.csv`, `outputs/tables/exp1_despeckle_synthetic.csv`, `outputs/tables/exp1_per_scan_metrics.csv`, `outputs/stage2_summary.json`, `outputs/figures/exp1_despeckle_grid.png`, and `outputs/figures/exp2_order_ablation.png`.
- Verified Exp 1/2 key numbers: ALL (`n=871`) `despeckled` ENL `293.65` (med `185.30`), EPI `0.5644` (vs Frost `0.1426`), CNR `1.0095` (vs Raw `0.9146`); synthetic `L=8` PSNR `25.00 dB` (+6.0 dB vs noisy `19.00 dB`), SSIM `0.6788`; `D→C` beats `C→D` in synthetic SSIM across all 3 levels (`L=4`: `0.4873` vs `0.4791`; `L=8`: `0.5632` vs `0.5513`; `L=16`: `0.6168` vs `0.6124`).
- Caught and fixed zero-subband `NaN` in `bayes_shrink_soft_threshold` via `tests/test_stage2_restore.py`, fixed test referencing dropped `busi_normal_001`, and polished figure spacing (`exp1_despeckle_grid.png`, `exp2_order_ablation.png`). Total suite: **`10/10` tests passing in `2.598s`**.
- Pushed Stage 2 + updated docs to `origin/main` (commit `f6aa41a`).
- Implemented and ran `src/stage3_segment.py` (`--block-size 35 --adaptive-c 10 --guard-margin 4`): wrote `871` unified handoff bundles (`217 MB`) under `data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz` matching HariPrannav's exact spec (`float32` images, `uint8` masks, `int32` boxes), `outputs/tables/exp2_seg_dice.csv`, `outputs/stage3_summary.json`, and `outputs/figures/exp2_roi_guard_overlay.png` (visually polished & verified).
- Honest Stage 3 watershed metrics (ALL `777` lesions, `0` fallbacks): BUSI Dice `0.1361` (med `0.0005`, IoU `0.0928`), BrEaST Dice `0.1594` (med `0.0000`, IoU `0.1095`), ALL Dice `0.1437` (IoU `0.0982`), median guarded NROI `0.9385` Auto / `0.8947` GT, top-border collisions `2` Auto / `6` GT. Visual inspection confirmed `blockSize=35` inside large masses catches dark posterior shadow rims instead of lesion interiors — proving why the report includes both Auto-ROI and GT-ROI tracks.
- Implemented and smoke-tested `src/attacks.py` exposing `apply_attack_suite(img_wm, bbox, seed=42)` (`16` deterministic attacks incl. strictly in-memory JPEG QF 90/75/50, Gauss σ `0.01–0.03`, single & combo quadrant copy-move/erase); fixed string-typed CSV filter bug; generated `outputs/figures/exp4_attack_grid.png` and `outputs/attacks_smoke_summary.json`.
- Wrote `tests/test_stage3_segment.py` and `tests/test_attacks.py`. Full test suite: **`15/15` passing in `2.460s`**.

## 🚧 Active File / Current Focus
- All of **Mayur R Keni's (`24BCE0686`)** deliverables per `docs/project-workload-handoff-specification.md` (Stages 1–3 + `src/attacks.py` + unified bundles + unit tests) are complete and verified locally. Ready to commit/push Stage 3 + Attack Engine and hand off to HariPrannav (`stage4_cad.py`, `stage5_watermark.py`, `eval_stats.py`).

## 🎯 Next Steps (Immediate)
1. Commit & push Stage 3, `src/attacks.py`, new tests, figures, and updated docs (decide whether to also commit `docs/project-workload-handoff-specification.md`).
2. Share `data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz` (`217 MB`, gitignored) out-of-band with HariPrannav, or let him run Stages 1–3 locally from the zips.
3. HariPrannav implements Stages 4–5 (`stage4_cad.py`, `stage5_watermark.py`, `eval_stats.py`) consuming the unified bundles + `attacks.apply_attack_suite`.

## 📝 Developer Notes & Context
- **Environment:** WSL2 (Linux), CPU-only, `.venv` Python `3.14.4`. Always run scripts with `.venv/bin/python` (or `source .venv/bin/activate`).
- **Immutability:** Never modify or delete files inside `data/raw/`. Note `:Zone.Identifier` sidecars are harmless Windows download metadata.
- **BrEaST Mask Gotcha:** `case010_tumor.png` has alpha `75`, so always parse BrEaST masks from RGB (`R > 127`), never alpha.
- **Report Filename:** Actual report is `docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx` (referenced earlier as `*_v2.docx`).
- **Algorithm 2 Fix:** Report line 10 clamps `w + 2m` directly; code must clamp corners `(x1, y1, x2, y2)` instead.
- **Session Wrap-Up:** Always follow `UPDATE_PROMPT.md` at the end of every session to update `Memory.md`, `DEVLOG.md`, and `Phases.md`.
