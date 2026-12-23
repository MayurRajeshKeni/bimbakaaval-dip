# RUNBOOK — BimbaKaaval Operations, Setup & Pipeline Guide

## Prerequisites

- **OS:** Windows 10/11 with **WSL2 (Ubuntu)** recommended, or native Linux / macOS.
- **Python:** `3.14.4` (verified inside `.venv` on WSL2; `requirements.txt` pins CPU-only PyTorch `2.16.0+cpu` and `xgboost-cpu==3.5.0`).
- **Disk Space:** ~300 MB for `data/raw/*.zip` + workspace for compressed `data/processed/*.npz`.
- **Datasets in `data/raw/` (do NOT modify or delete):**
  - `kaggle_BUSI_dataset.zip` (present)
  - `BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip` (present)
  - `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` (present, verified 256 rows)

---

## 1. Quick Start (Copy-Paste Commands)

### Linux / macOS / WSL2 (Bash)

**Terminal 1 — Environment setup & activation:**
```bash
cd ~/bimbakaaval-dip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

**Terminal 1 — Environment setup & activation (if running natively on Windows instead of WSL2):**
```powershell
cd $HOME\bimbakaaval-dip
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On WSL2, always invoke `.venv/bin/python` (or `source .venv/bin/activate` first) so you use the project's pinned CPU-only environment rather than system Python.

---

## Configuration (.env)

No `.env` file is required today; pipeline scripts will accept CLI flags with deterministic defaults. If environment overrides are introduced later, use:

| Variable | Default | Purpose |
|---|---|---|
| `BIMBAKAAVAL_RAW_DIR` | `data/raw` | Directory holding immutable source zip archives & BrEaST `.xlsx` |
| `BIMBAKAAVAL_PROCESSED_DIR` | `data/processed` | Destination for per-scan `256×256` `.npz` archives |
| `BIMBAKAAVAL_SPLITS_DIR` | `data/splits` | Destination for `manifest.csv` |
| `BIMBAKAAVAL_OUTPUTS_DIR` | `outputs` | Destination for tables, figures, and checkpoints |
| `BIMBAKAAVAL_SEED` | `42` | Global deterministic seed for CV splits, SMOTE, XGBoost, PyTorch |
| `BIMBAKAAVAL_TDUP` | `4` | 64-bit pHash Hamming threshold for BUSI near-duplicate clustering |

> **Production Disclaimer:** BimbaKaaval is a local offline research pipeline with no network server, API keys, authentication layer, CORS policy, or reverse proxy. Do not expose `data/raw/` or clinical metadata publicly, and never commit patient-identifiable data or secrets to Git (`.gitignore` already excludes `data/raw/`, `data/processed/`, `*.zip`, `*.npz`, `*.pt`, `*.pth`).

---

## Verify Live Health

Verify the virtual environment, required packages, and raw archive presence before running pipeline stages:

**Linux / macOS / WSL2:**
```bash
.venv/bin/python --version
ls -lh data/raw/
.venv/bin/python -c "import cv2, skimage, pywt, imagehash, xgboost, torch, openpyxl, docx; print('OK:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe --version
Get-ChildItem data\raw\
.\.venv\Scripts\python.exe -c "import cv2, skimage, pywt, imagehash, xgboost, torch, openpyxl, docx; print('OK:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

---

## Testing & Build Verification

Stage 1–3 & Attack Suite unit tests (`tests/test_stage1_ingest.py`, `tests/test_stage2_restore.py`, `tests/test_stage3_segment.py`, `tests/test_attacks.py`, **`15/15` passing in `2.460s`**) verify schema contracts, BrEaST labels, multi-mask handling, corner-clamped guard boxes, zero cross-fold pHash leakage, filter stability/determinism, unified handoff bundles, and zero-leakage quadrant tampering:

**Linux / macOS / WSL2:**
```bash
.venv/bin/python -m py_compile src/*.py tests/*.py
.venv/bin/python -m unittest discover -s tests -v
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe -m py_compile src\*.py tests\*.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## BimbaKaaval Stage Pipeline

```bash
# Stage 1 (implemented & verified): Ingest from zips, pHash dedup (T_dup=4), 5-fold CV manifest
.venv/bin/python src/stage1_ingest.py --t-dup 4 --guard-margin 4 --seed 42

# Stage 2 (implemented & verified): Despeckle-first restoration + Exp 1 (Lee/Frost/SRAD) & Exp 2 order ablation
.venv/bin/python src/stage2_restore.py --seed 42 --synth-per-group 20

# Stage 3 (implemented & verified): Adaptive watershed + B_guard (m=4 px) + unified handoff bundles
.venv/bin/python src/stage3_segment.py --block-size 35 --adaptive-c 10 --guard-margin 4

# Exp 4 Attack Engine smoke test & visual grid (implemented & verified)
.venv/bin/python src/attacks.py --seed 42
```

> Commands below are planned CLI interfaces (HariPrannav's scope) and are **not runnable yet** until implemented.

```bash
# Stage 4: Radiomic ML (XGBoost) & whole-image CNN (BUSI 5-fold CV + BrEaST 2-class)
.venv/bin/python src/stage4_cad.py

# Stage 5: Full-image vs Guarded-NROI DWT watermarking & attack/tamper suite
.venv/bin/python src/stage5_watermark.py

# Statistical equivalence summary (95% CI, TOST +/-2%/+/-3%, McNemar)
.venv/bin/python src/eval_stats.py
```

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` missing from zip | Expected — TCIA distributes the clinical spreadsheet separately from the PNG zip. Download it and place it in `data/raw/`, then re-run `stage1_ingest.py`. |
| Report filename not found (`*_v2.docx`) | Actual file in repo is `docs/BimbaKaaval_BCSE403L_Review1_Report_Final.docx`. |
| `Zone.Identifier` files inside `data/raw/` | Harmless Windows NTFS Alternate Data Stream sidecars created on download; ignore in scripts (`.zip` / `.xlsx` matching excludes them). |
| `case010_tumor.png` mask looks partially transparent | Its alpha channel contains value `75` while RGB channels are strictly `{0, 255}`. Always binarize masks from RGB (`R > 127`), never alpha. |
| BrEaST PNGs show weird border artifacts when converted to grayscale | All 256 BrEaST images are `RGBA` with alpha in `{0, 2, 3, 4, 6, 255}`. Composite onto black `(0, 0, 0)` before RGB→L grayscale conversion. |
| `pip install` downloads huge CUDA PyTorch wheels | Keep `--extra-index-url https://download.pytorch.org/whl/cpu` from `requirements.txt` and `torch==2.16.0+cpu`. |
| Slow execution or high RAM inside WSL2 | Limit DataLoader workers (`num_workers=0` or `2`), avoid extracting duplicate uncompressed PNG trees, and read compressed `.npz` shards. |
