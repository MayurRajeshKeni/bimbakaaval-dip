# Rules & AI Boundaries — BimbaKaaval

## 1. General Guidelines

- **Modularity:** One clear script per pipeline stage inside `src/` (`stage1_ingest.py`–`stage5_watermark.py`, `eval_stats.py`), with reusable pure functions and CLI flags (`argparse`).
- **Portability:** Use `pathlib.Path` (never hardcoded OS separators or absolute home paths) so scripts run cleanly on WSL2/Linux, macOS, and Windows.
- **Configuration:** Drive paths, seed (`42`), `T_dup` (`4`), guard margin (`4`), watermarking strength `α`, and tamper threshold `τ` via CLI flags / optional `BIMBAKAAVAL_*` env vars — never bury magic numbers inside loops.
- **Data Immutability:** **Never** write, extract into, rename, or delete anything inside `data/raw/`. Stream directly from `.zip` archives into `data/processed/` and `data/splits/`.
- **Reproducibility:** Pin global random seeds (`numpy`, `random`, `torch`, `xgboost`, `StratifiedKFold`, `SMOTE`) and record exact provenance in `data/splits/manifest.csv`.

---

## 2. Libraries & Tools

### Allowed (Pinned in `requirements.txt`)
- Core numerics & data: `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `openpyxl==3.1.5`
- Image processing & wavelets: `opencv-python==5.1.0.95`, `scikit-image==0.26.0`, `PyWavelets==1.10.0`, `pillow==13.0.0`, `ImageHash==5.0.3`
- ML / DL (CPU-only): `scikit-learn==1.10.0`, `imbalanced-learn==0.14.2`, `xgboost-cpu==3.5.0`, `torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`
- Plots, docs & progress: `matplotlib==3.11.2`, `python-docx==1.2.0`, `pypdf==7.4.2`, `tqdm==4.70.2`, Python stdlib (`zipfile`, `hashlib`, `argparse`, `json`, `csv`, `unittest`)

### Avoid
- CUDA/GPU-only PyTorch builds (breaks pinned CPU-only WSL2 setup).
- Unlisted heavy dependencies (e.g., TensorFlow, Keras, MONAI, albumentations) unless explicitly approved and pinned in `requirements.txt`.
- Modifying `requirements.txt` silently or upgrading major versions mid-experiment.
- Using `INTER_CUBIC` / `INTER_LINEAR` on binary masks (causes gray ringing — always use `INTER_NEAREST`).
- Reading BrEaST masks from the alpha channel (`case010_tumor.png` has alpha=75 — always use RGB `R > 127`).

---

## 3. Architecture, Concurrency & Performance Rules

- **Despeckle-First Order:** Primary restoration must run `ln → Wiener → Haar DWT BayesShrink → IDWT → exp → CLAHE`. Never apply CLAHE before homomorphic filtering in the primary track.
- **Corner-Clamped Guard Margin:** Always compute `B_guard` by clamping corners `(x1, y1, x2, y2)` with `m = 4 px`, never clamping `w + 2m` directly.
- **Strict Anti-Leakage:**
  - Deduplicate BUSI *before* splitting into 5 stratified folds.
  - Drop **all** members of cross-class colliding duplicate clusters.
  - Fit scalers, feature selectors, and `SMOTE` strictly **inside** each training fold.
  - Exclude geometric shape features on the 3-class BUSI task (prevents Normal square window shortcut bias).
- **CPU-Friendly Execution:** Keep PyTorch DataLoaders light (`num_workers=0` or `2`), avoid loading all full-res uncompressed PNGs into RAM simultaneously, and save compressed `.npz` shards.

---

## 4. Error & Security Handling

- **Fail Loudly on Data Errors:** Never silently skip corrupt zip entries, unexpected mask channels, or mismatched image/mask dimensions. Raise explicit exceptions referencing the offending archive entry path and exit non-zero.
- **Structured Stage Summary / Error Output:** CLI scripts should emit a concise summary (or structured JSON on `--json-summary`) containing:
  ```json
  {
    "stage": "stage1_ingest",
    "status": "ok | warning | error",
    "exit_code": 0,
    "warnings": [],
    "error": null,
    "counts": {}
  }
  ```
- **Exit Codes:** `0` = success (warnings allowed, e.g., missing optional BrEaST `.xlsx` noted explicitly); `1` = runtime/data integrity error; `2` = invalid CLI arguments.
- **Git & Privacy Hygiene:** Never commit `data/raw/`, `data/processed/`, `*.zip`, `*.npz`, `*.pt`, `*.pth`, `*:Zone.Identifier`, or clinical spreadsheets.

---

## 5. AI Instructions (Antigravity Constraints)

1. **Do not hallucinate performance metrics.** Only report observed test, build, lint, dataset-audit, or benchmark outputs actually executed in-session. Use `(pending)` / `(pending benchmark)` for unrun stages.
2. **Read `Memory.md`, `Rules.md`, and `DEVLOG.md` before writing new code**, and keep `Memory.md`, `DEVLOG.md`, and `Phases.md` updated whenever project files change (plus `PRD.md` / `Architecture.md` / `RUNBOOK.md` when contracts or commands change).
3. **Stay in scope** and keep all outputs strictly grounded and functional — no fabricated metrics, no dummy/placeholder UI controls, and no unrequested refactors or deletions inside `data/raw/`.
