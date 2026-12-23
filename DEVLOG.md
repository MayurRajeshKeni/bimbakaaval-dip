# Development Log — BimbaKaaval

# Development Log - Session 2026-12-22

## 1. What Was Built Today (High-Level Summary)
- Audited the project workspace, `requirements.txt`, git state (`129520a`), and [BimbaKaaval_BCSE403L_Review1_Report_Final.docx](docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx) (Sections 3.1–3.5, Algorithms 1–4).
- Performed a complete read-only inspection of both raw zip archives (`kaggle_BUSI_dataset.zip` and `BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip`), verifying counts, naming patterns, image/mask modes, color channels, multi-mask overlaps, and SHA-256 / 64-bit pHash duplicates.
- Simulated BUSI pHash union-find deduplication across `T_dup ∈ {0, 2, 4, 6}` and locked Stage 1 defaults (`T_dup = 4`, drop cross-class conflict clusters, union multi-masks, stream zips read-only, corner-clamped `m = 4 px` guard box).
- Set up the full Prahari-style project documentation and AI workflow suite: `PRD.md`, `Architecture.md`, `Design.md`, `RUNBOOK.md`, `README.md`, `Phases.md`, `Rules.md`, `Memory.md`, `DEVLOG.md`, and `UPDATE_PROMPT.md`.

## 2. Significance & Engineering Purpose
Running a strict data audit **before** writing ingestion code uncovered four real-world traps that would have silently corrupted downstream CAD and watermarking experiments:
1. **Missing BrEaST clinical spreadsheet:** The TCIA PNG zip contains 0 non-PNG files, meaning external 2-class evaluation cannot map `case001..case256` to `benign`/`malignant` until the separate `.xlsx` is downloaded.
2. **Label-conflicting duplicates in BUSI:** `benign (433)` and `malignant (145)` are byte-identical (SHA-256), and 8 connected components mix classes at `T_dup = 4`. Naive splitting leaks exact copies across train/test; greedy dedup biases toward `benign` alphabetically.
3. **Mixed mask encodings & transparent alpha:** BUSI mixes mode `'1'`, `'RGB'`, and 2 `'RGBA'` masks, while BrEaST `case010_tumor.png` has alpha `75` with binary `{0, 255}` RGB. All 256 BrEaST images are `RGBA` with semi-transparent border pixels.
4. **Algorithm 2 guard-box clamping edge case:** Clamping `w + 2m` directly shifts the right/bottom box border when `x < m` or `y < m`; corner clamping preserves the exact guarded region.

Establishing `Architecture.md`, `Rules.md`, and `Memory.md` now guarantees that Stages 1–5 share immutable `.npz`/`manifest.csv` contracts and never report fabricated metrics.

## 3. Core Code Concepts Explained Simply
- **Key Functions / Methods (used in audit & planned for `stage1_ingest.py`):**
  - `zipfile.ZipFile` read-only streaming into `io.BytesIO` → `PIL.Image.open` avoids mutating `data/raw/` or duplicating 270 MB of PNGs.
  - `imagehash.phash(im, hash_size=8)` produces a 64-bit DCT perceptual hash invariant to minor contrast/scaling tweaks.
  - Union-Find (Disjoint Set Union with path compression) groups near-duplicate scans transitively when `HammingDistance(h_i, h_j) ≤ T_dup`, exposing multi-hop conflict clusters.
- **Time & Space Complexity:**
  - Pairwise 64-bit pHash clustering over $N$ scans: $O(N^2)$ time (`780 × 779 / 2 ≈ 303k` comparisons, < 1 second on CPU) and $O(N)$ space for hashes + DSU parent array.
  - Union-Find operations with path compression: $O(\alpha(N))$ amortized per merge/find.
- **Why Not the Naive Way?**
  - *Greedy single-pass dedup (report Alg 1 literal):* Depends on iteration order! Iterating `benign` before `malignant` silently keeps the `benign` label on `benign (433)` == `malignant (145)` instead of discarding ambiguous conflicting scans.
  - *Bicubic resize on masks:* Introduces intermediate gray values (`0..255`) along contours, corrupting tight bounding boxes and binary ROI/NROI partitioning — always use `INTER_NEAREST`.
  - *Reading mask alpha channel:* Breaks on `case010_tumor.png` (alpha=`75`) and `RGB` masks without alpha — RGB `> 127` works uniformly across all BUSI and BrEaST masks.

## 4. Viva / Interview Quick-Check
1. **Q:** Why did we pick `T_dup = 4` for 64-bit pHash deduplication on BUSI instead of `0` or `6`?
   **A:** At `T_dup = 0`, 41 near-duplicate pairs (including 5 extra cross-class conflict components) leak past exact hash matching; at `T_dup = 4`, cross-class conflict clusters plateau at 8 components (18 scans dropped, identical at `T_dup = 6`) while retaining `619` unique scans (`332` benign, `193` malignant, `94` normal) for balanced 5-fold stratified CV.
2. **Q:** Why must `img_raw_u8` be stored in Stage 1's `.npz` instead of only the despeckled `I_final`?
   **A:** Experiments 1 and 2 explicitly benchmark `Raw`, `Lee`, `Frost`, `SRAD`, and inverted `CLAHE → Despeckle` on identical un-restored `256×256` inputs; storing only `I_final` would prevent fair ablation without re-ingesting raw zips.
3. **Q:** Why is `m = 4 px` chosen as the guard margin around the ROI bounding box in Stage 3?
   **A:** On a `256×256` image, a 2-level 2D Haar DWT produces `64×64` detail sub-bands (`LH2`, `HL2`) where each wavelet coefficient spans a `4×4 px` spatial block; padding by `m = 4 px` puts at least one full wavelet coefficient span between NROI embedding taps and diagnostic ROI pixels.

---

# Development Log - Session 2026-12-22 (Stage 1 Execution & Verification)

## 1. What Was Built Today (High-Level Summary)
- Verified `data/raw/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` (`256 × 21`, `154` benign / `98` malignant / `4` normal, `7` `&`-delimited `Mask_other_filename` rows matching zip entries 100%).
- Implemented and executed `src/stage1_ingest.py` (`--t-dup 4 --guard-margin 4 --seed 42`), generating `1,036` compressed `.npz` archives (`57 MB`), `data/splits/manifest.csv` (`1,036` rows), `outputs/stage1_summary.json`, `outputs/figures/stage1_dedup_audit.png`, and `outputs/figures/stage1_conflict_samples.png`.
- Wrote and passed `tests/test_stage1_ingest.py` (`6/6` tests OK in `2.315s`).
- Visually inspected all 8 dropped BUSI cross-class conflict clusters (18 scans) — every single cluster is an authentic duplicate image with conflicting labels — and fixed minor legend spacing in panel (c) of `stage1_dedup_audit.png`.

## 2. Significance & Engineering Purpose
Stage 1 establishes the single immutable source of truth (`manifest.csv` + `data/processed/*.npz`) for Stages 2–5. Joining BrEaST metadata verified exact 1:1 alignment with zip masks, cross-dataset pHash checking confirmed **0** near-duplicate collisions between BUSI and BrEaST, and flagging `4` oversized GT bboxes (`>65%` frame) plus `6` top-border guard collisions (`guard_bbox_y == 0`) gives Stage 5 advance visibility into NROI capacity and header-placement edge cases.

## 3. Core Code Concepts Explained Simply
- **Key Functions / Methods:**
  - `composite_rgba_on_black` & `decode_mask_to_binary` normalize heterogeneous PNG encodings (`RGB`, `RGBA`, mode `'1'`) uniformly without touching alpha on masks.
  - `compute_guard_bbox` fixes Algorithm 2's clamping edge case by clamping `(x1, y1, x2, y2)` corners instead of `w + 2m`.
  - `cluster_phash_records` runs union-find over 64-bit integer XOR popcounts (`(hi ^ hj).bit_count() <= t_dup`) and removes entire cross-class conflict components.
- **Time & Space Complexity:**
  - Full ingestion (`1,036` PNGs + mask decoding + resizing + compression): $O(N \cdot H \cdot W)$ time, ~22 seconds total on CPU, `57 MB` on disk.
  - Pairwise pHash dedup & cross-dataset check: $O(N^2)$ bitwise XOR/popcounts (<1 s in Python).
- **Why Not the Naive Way?**
  - Skipping visual verification of dropped clusters risks discarding genuinely distinct scans; rendering `stage1_conflict_samples.png` confirmed all 8 dropped clusters (`G23`–`G89`, including `d=4` pair `G81`) are true duplicates with conflicting diagnoses.

## 4. Viva / Interview Quick-Check
1. **Q:** Why did we assert `guard_bbox_y == 0` counts in Stage 1?
   **A:** Stage 5 embeds the blind 64-bit ROI recovery header in fixed top-border NROI coefficients of `LH2`/`HL2`; knowing up front that `6` lesion scans touch the top guard border lets Stage 5 handle header placement safely without overwriting tumor pixels.
2. **Q:** How does `tests/test_stage1_ingest.py` guarantee zero leakage across CV folds?
   **A:** It verifies every `dup_conflict_class=True` row is excluded and checks all $\binom{619}{2}$ pairs among kept BUSI scans to assert `HammingDistance(phash_i, phash_j) > 4`.
3. **Q:** Why is `pixel_size`, `birads`, and `verification` included in `manifest.csv` for BrEaST?
   **A:** They enable downstream subgroup/error analysis (e.g., checking whether CAD errors cluster on biopsy-confirmed vs follow-up lesions or specific BI-RADS grades) without re-joining the Excel file.

---

# Development Log - Session 2026-12-23 (Stage 2 Restoration & Exp 1/2 Baselines)

## 1. What Was Built Today (High-Level Summary)
- Implemented `src/stage2_restore.py` covering Algorithm 1 (Stage 2), Exp 1 classical speckle baselines (`Raw`, `Lee 5×5`, `Frost 5×5`, `SRAD 15 iter`, `Log-Wiener+Haar` pre-CLAHE, `Despeckle→CLAHE`), and Exp 2 inverted-order ablation (`CLAHE→Despeckle`).
- Processed all `871` retained scans (`619` BUSI CV + `252` BrEaST external test) into `data/processed/restored/<scan_id>.npz` (`125 MB`), saving `img_despeckled_u8`, `img_final_u8`, and `img_inv_clahe_first_u8`.
- Computed paired no-reference metrics (ENL, EPI, CNR) across all `871` scans (`777` lesion scans for CNR) and synthetic multiplicative Gamma speckle benchmarks (`L ∈ {4, 8, 16}`, `n=100` stratified scans), saved to `outputs/tables/exp1_*.csv` and `outputs/stage2_summary.json`.
- Generated and visually polished `outputs/figures/exp1_despeckle_grid.png` and `outputs/figures/exp2_order_ablation.png`.
- Wrote `tests/test_stage2_restore.py`; caught and fixed a real zero-subband `NaN` in `bayes_shrink_soft_threshold` (`pywt.threshold` divides `0/0` when threshold is `0`). Full test suite: **`10/10` OK in `2.598s`**.

## 2. Significance & Engineering Purpose
Separating **`despeckled` (pre-CLAHE)** from **`final` (`Despeckle→CLAHE`)** and **`clahe_first` (`CLAHE→Despeckle`)** makes Exp 1 & Exp 2 scientifically airtight:
- Pure `Log-Wiener+Haar` achieves **4.9× ENL** over Raw (`293.65` vs `60.17`), **4.0× higher EPI** than Frost (`0.5644` vs `0.1426`, avoiding severe edge blur), **+10.4% CNR** (`1.0095` vs `0.9146`), and **+6.0 dB PSNR / +0.227 SSIM** at `L=8` synthetic Gamma speckle.
- Adding CLAHE intentionally lowers pixel-wise PSNR against the raw reference and drops ENL, which is expected for local contrast stretching — yet **`Despeckle→CLAHE` strictly beats `CLAHE→Despeckle` in synthetic SSIM at every noise level** (`L=4`: `0.4873` vs `0.4791`; `L=8`: `0.5632` vs `0.5513`; `L=16`: `0.6168` vs `0.6124`). Meanwhile, `CLAHE→Despeckle` yields slightly higher no-reference ENL (`95.35` vs `73.35`) because smoothing happens last — reinforcing why downstream CAD evaluation (Stage 4 Exp 2) is essential.

## 3. Core Code Concepts Explained Simply
- **Key Functions / Methods:**
  - `adaptive_wiener_filter`: local MSE shrinkage using `uniform_filter` (`reflect` padding) — avoids `scipy.signal.wiener` NaN issues on constant black ultrasound borders.
  - `bayes_shrink_soft_threshold`: Donoho MAD noise estimator ($\hat{\sigma}_n = \text{median}(|HH|)/0.6745$) + Chang-Yu-Vetterli adaptive threshold $T = \hat{\sigma}_n^2 / \hat{\sigma}_x$, guarded against zero sub-bands.
  - `select_homogeneous_bg_mask` & `select_cnr_ring_mask`: mask regions derived **strictly from Raw + GT mask** and reused identically across every filter so ENL and CNR are strictly paired.
- **Time & Space Complexity:**
  - Vectorized `Lee`, `Frost` (`5×5` loop), `SRAD` (`15` iterations), and `Log-Wiener+Haar` on `256×256` run at ~13 scans/sec on CPU (~75–90s for all `871` scans + `300` synthetic benchmarks).
  - Storage: `125 MB` compressed for `871` restored `.npz` shards (omitting Lee/Frost/SRAD images not needed downstream).
- **Why Not the Naive Way?**
  - *Comparing `Despeckle→CLAHE` directly to `Raw`/`Lee`/`Frost`/`SRAD` without reporting pre-CLAHE `despeckled`:* Conflates contrast stretching with denoising, making PSNR/ENL comparisons unfair.
  - *Calling `pywt.threshold(B, 0.0, 'soft')` unconditionally:* Produces `NaN` on flat zero detail sub-bands via `0.0 / 0.0` inside PyWavelets.

## 4. Viva / Interview Quick-Check
1. **Q:** Why did Frost get slightly higher ENL (`304.43`) than our pure `Log-Wiener+Haar` (`293.65`), yet we still highlight a major drawback of Frost?
   **A:** Frost's exponential damping blurred lesion and tissue edges heavily, collapsing its Edge Preservation Index (`EPI`) to **`0.1426`** vs **`0.5644`** for `Log-Wiener+Haar` (visually visible on the blurred `LEFT BREAST` text and lesion boundary in `exp1_despeckle_grid.png`).
2. **Q:** Why does `Despeckle→CLAHE` have lower PSNR (`18.29 dB`) than `noisy` (`19.00 dB`) on synthetic `L=8` speckle while having much higher SSIM (`0.5632` vs `0.4517`)?
   **A:** CLAHE intentionally remaps local brightness histograms relative to the un-enhanced reference, which increases mean-squared intensity error (lowering PSNR). Pre-CLAHE `despeckled` jumps to **`25.00 dB`** PSNR and **`0.6788`** SSIM, isolating the despeckler's true fidelity gain.
3. **Q:** Why did `tests/test_stage2_restore.py` catch a real bug that our full-dataset run didn't trigger?
   **A:** Real ultrasound scans always have non-zero Haar detail, so `pywt.threshold` never hit `thr == 0.0`; testing synthetic flat/zero inputs exposed PyWavelets' `0/0 → NaN` edge case, which we guarded cleanly.

---

# Development Log - Session 2026-12-23 (Stage 3 Segmentation, Handoff Bundles & Exp 4 Attack Engine)

## 1. What Was Built Today (High-Level Summary)
- Implemented and ran `src/stage3_segment.py` (Algorithm 2: `blockSize=35` Gaussian adaptive threshold, valid-sector mask for BrEaST corners, `open disk(3)`, `close disk(5)`, distance-transform marker-controlled watershed on Sobel gradient, fixed `(64, 64, 128, 128)` ROI for Normal, corner-clamped `m = 4 px` `B_guard` & `M_NROI`).
- Exported `871` unified handoff bundles (`217 MB`) under `data/processed/bundles/{BUSI,BrEaST}/<scan_id>.npz` matching HariPrannav's exact handoff contract (`img_raw`, `img_despeckled`, `img_despeckle_first`, `img_clahe_first` as `float32 [0,1]`; `m_roi_*`, `m_nroi_*` as `uint8 {0,1}`; `bbox_*`, `guard_*` as `int32 (4,)`).
- Logged honest Auto-Watershed Dice/IoU vs GT-ROI in `outputs/tables/exp2_seg_dice.csv` (`ALL n=777`: mean Dice `0.1437`, IoU `0.0982`, `0` fallbacks, median NROI `0.939` Auto / `0.895` GT; top-border collisions `2` Auto / `6` GT) and generated/polished `outputs/figures/exp2_roi_guard_overlay.png`.
- Implemented `src/attacks.py` exposing `apply_attack_suite(img_wm, bbox, seed=42)` with `16` deterministic attacks (`clean`, in-memory JPEG QF 90/75/50, Gauss `σ = 0.01–0.03`, single-quadrant copy-move & erase `Q1..Q4`, combo `Q1+Q4`), fixed a `str >= float` CSV filter bug in its CLI demo, and generated `outputs/figures/exp4_attack_grid.png` + `outputs/attacks_smoke_summary.json`.
- Added `tests/test_stage3_segment.py` and `tests/test_attacks.py`. Full suite passes **`15/15` in `2.460s`**.

## 2. Significance & Engineering Purpose
This session finishes **100% of Mayur's assigned workload** (`Stages 1–3 + Exp 4 Attack Suite`) and hands HariPrannav clean, drop-in `.npz` bundles and an isolated, in-memory attack engine. Crucially, visual inspection of median-Dice lesions in `exp2_roi_guard_overlay.png` uncovered a textbook ultrasound DIP insight: a `35×35` adaptive Gaussian window fits *inside* large hypoechoic masses, making the lesion center match its own local mean so only the thin dark posterior shadow rim fires. Reporting this honestly validates why the paper evaluates **both Auto-ROI and GT-ROI tracks**.

## 3. Core Code Concepts Explained Simply
- **Key Functions / Methods:**
  - `segment_watershed_roi`: strictly unsupervised watershed (never reads GT masks!), masks out pure-black BrEaST sector corners via eroded `img_raw_u8 > 5`, and picks the top interior dark blob using a gentle spatial/intensity prior.
  - `compute_guard_bbox`: corner-clamped `m = 4 px` box ensuring zero edge shift near `x = 0` or `y = 0`.
  - `jpeg_roundtrip_in_memory`: `cv2.imencode('.jpg', ...)` + `cv2.imdecode(..., IMREAD_GRAYSCALE)` keeps JPEG attacks RAM-only and bit-reproducible.
  - `apply_attack_suite`: guarantees exact row-major `[Q1=TL, Q2=TR, Q3=BL, Q4=BR]` tampering with **zero collateral edits** outside flagged quadrants (verified pixel-by-pixel in `test_attacks.py`).
- **Time & Space Complexity:**
  - Stage 3 segmentation + compressed bundle export: ~16 scans/sec on CPU (~53s for `871` scans), `217 MB` bundles on disk (`~398 MB` total under `data/processed/`).
  - Attack suite per scan: 16 in-memory transforms on `256×256` `uint8`, milliseconds per scan.
- **Why Not the Naive Way?**
  - *Writing JPEG attacks to temp files:* Slow, messy, risks stale artifacts and cross-platform path bugs.
  - *Cherry-picking high-Dice lesions for figures:* Hides classical watershed's real weakness on diffuse masses; selecting the **median-Dice** scan per group is scientifically honest and directly supports the dual-track design.
  - *Skipping a black-sector mask on BrEaST:* Curved scanner corners equal `0`, causing adaptive thresholding to mistake background margins for dark tumors.

## 4. Viva / Interview Quick-Check
1. **Q:** Why did classical `blockSize=35` adaptive-threshold watershed get low median Dice (`0.00`) in `outputs/tables/exp2_seg_dice.csv`?
   **A:** Large hypoechoic tumors exceed `35×35 px`, so the local Gaussian mean inside the mass equals the tumor intensity itself; thin dark posterior shadows or tissue folds trigger stronger local contrast, motivating our GT-ROI upper-bound track alongside Auto-ROI.
2. **Q:** Why does `src/attacks.py` require `uint8` `[0, 255]` images while Stage 4 expects `float32` `[0, 1]`?
   **A:** JPEG compression (`cv2.imencode`) natively operates on 8-bit integers; keeping watermarking & attacks in `uint8` avoids repeated float↔int rounding drift before Stage 5 computes BER/NC and quadrant pHash distances.
3. **Q:** How does `test_attacks.py` prove localization ground truth is trustworthy?
   **A:** It checks pixel-level `arr != img` inside all 4 quadrants and asserts tampered attacks edit **every flagged quadrant** and modify **zero pixels** inside unflagged quadrants.
