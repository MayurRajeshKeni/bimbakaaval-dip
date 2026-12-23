"""Stage 2: Despeckle-first homomorphic restoration, order ablation & Exp 1 baselines.

Implements Algorithm 1 (Stage 2 portion) and Experiments 1 & 2 (restoration side)
for BimbaKaaval (BCSE403L):
- Primary pipeline (Despeckle-First):
    ln(I + eps) -> 5x5 Adaptive Wiener -> 1-level 2D Haar DWT BayesShrink
    -> IDWT -> exp - eps -> CLAHE (8x8, clipLimit=2.0)
- Pure despeckler output (pre-CLAHE) reported separately for apples-to-apples
  comparison against classical speckle filters.
- Inverted order ablation (CLAHE -> Despeckle):
    CLAHE (8x8, clipLimit=2.0) -> ln(I + eps) -> 5x5 Wiener -> Haar BayesShrink
    -> IDWT -> exp - eps
- Classical baselines: Lee (1980), Frost (1982), and SRAD (Yu & Acton, 2002).
- No-reference metrics across all 871 retained scans (619 BUSI + 252 BrEaST):
    ENL (paired homogeneous background patch), EPI (Laplacian correlation),
    CNR (lesion ROI vs outer ring using GT masks on the 777 lesion scans).
- Synthetic multiplicative Gamma speckle benchmark (L in {4, 8, 16}):
    PSNR & SSIM across a stratified subset of retained scans.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from scipy.ndimage import uniform_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

IMG_SIZE = 256
HOMO_EPS = 1.0 / 255.0

# Okabe-Ito publication palette (Design.md)
COLOR_PRIMARY = "#0072B2"
COLOR_ALERT = "#D55E00"
COLOR_BASE = "#009E73"
COLOR_WARN = "#E69F00"
COLOR_NEUTRAL = "#6B7280"
COLOR_ACCENT = "#CC79A7"


def _local_mean_var(img: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local mean and variance using uniform box filter with reflect padding."""
    mean = uniform_filter(img, size=window, mode="reflect")
    mean_sq = uniform_filter(img * img, size=window, mode="reflect")
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return mean, var


def adaptive_wiener_filter(img: np.ndarray, window: int = 5) -> np.ndarray:
    """Analytical local MSE adaptive Wiener filter (safe on constant regions)."""
    mean, var = _local_mean_var(img, window=window)
    noise_var = float(np.mean(var))
    if noise_var <= 1e-12:
        return img.copy()
    gain = np.maximum(var - noise_var, 0.0) / np.maximum(var, noise_var)
    return mean + gain * (img - mean)


def bayes_shrink_soft_threshold(detail: np.ndarray, sigma_n: float) -> np.ndarray:
    """Apply Chang-Yu-Vetterli BayesShrink soft thresholding to a wavelet sub-band."""
    sigma_y2 = float(np.mean(detail * detail))
    if sigma_y2 <= 1e-18:
        return np.zeros_like(detail)
    sigma_x = float(np.sqrt(max(sigma_y2 - sigma_n * sigma_n, 0.0)))
    if sigma_x <= 1e-12:
        return np.zeros_like(detail)
    thr = (sigma_n * sigma_n) / sigma_x
    if thr <= 1e-12:
        return detail.copy()
    return pywt.threshold(detail, value=thr, mode="soft")


def homomorphic_wiener_haar_despeckle(
    img_01: np.ndarray, window: int = 5, eps: float = HOMO_EPS
) -> np.ndarray:
    """Log-domain 5x5 Adaptive Wiener + 2D Haar DWT BayesShrink + exp mapping."""
    img_f = np.clip(img_01.astype(np.float64), 0.0, 1.0)
    img_log = np.log(img_f + eps)
    img_wiener = adaptive_wiener_filter(img_log, window=window)

    ll, (lh, hl, hh) = pywt.dwt2(img_wiener, wavelet="haar")
    sigma_n = float(np.median(np.abs(hh)) / 0.6745)
    lh_d = bayes_shrink_soft_threshold(lh, sigma_n)
    hl_d = bayes_shrink_soft_threshold(hl, sigma_n)
    hh_d = bayes_shrink_soft_threshold(hh, sigma_n)

    rec_log = pywt.idwt2((ll, (lh_d, hl_d, hh_d)), wavelet="haar")
    rec_log = rec_log[: img_f.shape[0], : img_f.shape[1]]
    out = np.exp(rec_log) - eps
    return np.clip(out, 0.0, 1.0)


def apply_clahe_01(
    img_01: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply CLAHE on uint8 representation and return float64 in [0, 1]."""
    img_u8 = np.clip(np.rint(img_01 * 255.0), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    out_u8 = clahe.apply(img_u8)
    return out_u8.astype(np.float64) / 255.0


def restore_despeckle_first(
    img_01: np.ndarray, window: int = 5, clip_limit: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Primary BimbaKaaval order: Despeckle -> CLAHE. Returns (despeckled, final)."""
    despeckled = homomorphic_wiener_haar_despeckle(img_01, window=window)
    final = apply_clahe_01(despeckled, clip_limit=clip_limit, tile_grid=(8, 8))
    return despeckled, final


def restore_clahe_first(
    img_01: np.ndarray, window: int = 5, clip_limit: float = 2.0
) -> np.ndarray:
    """Inverted ablation order: CLAHE -> Despeckle."""
    enhanced = apply_clahe_01(img_01, clip_limit=clip_limit, tile_grid=(8, 8))
    return homomorphic_wiener_haar_despeckle(enhanced, window=window)


def lee_filter(img_01: np.ndarray, window: int = 5) -> np.ndarray:
    """Classical J.-S. Lee (1980) multiplicative speckle filter."""
    img = np.clip(img_01.astype(np.float64), 0.0, 1.0)
    mean, var = _local_mean_var(img, window=window)
    valid = img > (5.0 / 255.0)
    if np.any(valid):
        cov2_local = var[valid] / (mean[valid] * mean[valid] + 1e-8)
        cu2 = float(np.percentile(cov2_local, 25))
    else:
        cu2 = 0.0
    cu2 = max(cu2, 1e-6)
    noise_var = mean * mean * cu2
    denom = var * (1.0 + cu2)
    weight = np.where(denom > 1e-12, (var - noise_var) / np.maximum(denom, 1e-12), 0.0)
    weight = np.clip(weight, 0.0, 1.0)
    return np.clip(mean + weight * (img - mean), 0.0, 1.0)


def frost_filter(img_01: np.ndarray, window: int = 5, damping: float = 1.0) -> np.ndarray:
    """Vectorized Frost et al. (1982) exponentially damped multiplicative filter."""
    img = np.clip(img_01.astype(np.float64), 0.0, 1.0)
    mean, var = _local_mean_var(img, window=window)
    ci2 = var / (mean * mean + 1e-8)

    pad = window // 2
    padded = np.pad(img, pad, mode="reflect")
    h, w = img.shape
    num = np.zeros_like(img)
    den = np.zeros_like(img)
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            dist = float(np.hypot(dx, dy))
            wt = np.exp(-damping * ci2 * dist)
            shifted = padded[pad + dy : pad + dy + h, pad + dx : pad + dx + w]
            num += wt * shifted
            den += wt
    out = num / np.maximum(den, 1e-12)
    return np.clip(out, 0.0, 1.0)


def srad_filter(
    img_01: np.ndarray, n_iter: int = 15, dt: float = 0.15
) -> np.ndarray:
    """Vectorized Yu & Acton (2002) Speckle Reducing Anisotropic Diffusion (SRAD)."""
    img = np.clip(img_01.astype(np.float64), 1e-4, 1.0)
    valid = img > (5.0 / 255.0)
    if np.any(valid):
        mean_v = float(np.mean(img[valid]))
        var_v = float(np.var(img[valid]))
        q0_init = float(np.sqrt(max(var_v, 1e-8)) / max(mean_v, 1e-4))
    else:
        return img.copy()

    out = img.copy()
    for t in range(n_iter):
        q0 = q0_init * float(np.exp(-t / 6.0))
        q02 = max(q0 * q0, 1e-6)

        # Forward differences (replicate boundary)
        dN = np.vstack([out[0:1, :], out[:-1, :]]) - out
        dS = np.vstack([out[1:, :], out[-1:, :]]) - out
        dW = np.hstack([out[:, 0:1], out[:, :-1]]) - out
        dE = np.hstack([out[:, 1:], out[:, -1:]]) - out

        g2 = (dN * dN + dS * dS + dW * dW + dE * dE) / (out * out + 1e-8)
        lap = (dN + dS + dW + dE) / (out + 1e-8)

        num = 0.5 * g2 - (1.0 / 16.0) * (lap * lap)
        den = (1.0 + 0.25 * lap) ** 2 + 1e-8
        q2 = np.maximum(num / den, 0.0)

        c = 1.0 / (1.0 + (q2 - q02) / (q02 * (1.0 + q02)))
        c = np.clip(c, 0.0, 1.0)

        cN = np.vstack([c[0:1, :], c[:-1, :]])
        cS = np.vstack([c[1:, :], c[-1:, :]])
        cW = np.hstack([c[:, 0:1], c[:, :-1]])
        cE = np.hstack([c[:, 1:], c[:, -1:]])

        # Divergence using symmetric neighbor diffusion coefficients
        div = 0.5 * (
            (c + cN) * dN + (c + cS) * dS + (c + cW) * dW + (c + cE) * dE
        )
        out = np.clip(out + (dt / 4.0) * div, 1e-4, 1.0)
    return out


def select_homogeneous_bg_mask(raw_01: np.ndarray, gt_mask_u8: np.ndarray, patch: int = 16) -> np.ndarray:
    """Select the lowest-variance non-border background patch mask from RAW scan.

    Returns a boolean (256, 256) mask reused identically across all filters so ENL
    comparisons are strictly paired on the exact same spatial region.
    """
    h, w = raw_01.shape
    mask_exclude = gt_mask_u8 > 0
    best_var = float("inf")
    best_box = (0, 0, patch, patch)
    found = False

    for y in range(0, h - patch + 1, patch // 2):
        for x in range(0, w - patch + 1, patch // 2):
            if np.any(mask_exclude[y : y + patch, x : x + patch]):
                continue
            p = raw_01[y : y + patch, x : x + patch]
            # Exclude empty/black border regions and saturated text overlays
            m_val = float(np.mean(p))
            if m_val < 0.08 or m_val > 0.92:
                continue
            if float(np.mean(p > 0.02)) < 0.95:
                continue
            v = float(np.var(p))
            if v < best_var and v > 1e-8:
                best_var = v
                best_box = (x, y, patch, patch)
                found = True

    bg_mask = np.zeros((h, w), dtype=bool)
    if found:
        bx, by, bw, bh = best_box
        bg_mask[by : by + bh, bx : bx + bw] = True
    else:
        # Fallback: non-lesion mid-intensity pixels
        bg_mask = (~mask_exclude) & (raw_01 > 0.08) & (raw_01 < 0.92)
    return bg_mask


def select_cnr_ring_mask(gt_mask_u8: np.ndarray, guard_margin: int = 4, ring_width: int = 16) -> np.ndarray:
    """Build perilesional background ring outside m=4 px dilation for paired CNR."""
    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * guard_margin + 1, 2 * guard_margin + 1))
    k_outer = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * (guard_margin + ring_width) + 1, 2 * (guard_margin + ring_width) + 1)
    )
    inner = cv2.dilate(gt_mask_u8, k_inner) > 0
    outer = cv2.dilate(gt_mask_u8, k_outer) > 0
    ring = outer & (~inner)
    if int(ring.sum()) < 25:
        ring = ~(gt_mask_u8 > 0)
    return ring


def compute_enl(img_01: np.ndarray, bg_mask: np.ndarray) -> float:
    """Equivalent Number of Looks: (mean / std)^2 over paired background patch."""
    vals = img_01[bg_mask]
    if vals.size < 10:
        return float("nan")
    std = float(np.std(vals))
    if std <= 1e-8:
        return float("nan")
    mean = float(np.mean(vals))
    return (mean / std) ** 2


def compute_epi(raw_01: np.ndarray, filt_01: np.ndarray) -> float:
    """Edge Preservation Index via correlation of Laplacian responses (Sattar et al.)."""
    lap_r = cv2.Laplacian(raw_01.astype(np.float64), cv2.CV_64F, ksize=3)
    lap_f = cv2.Laplacian(filt_01.astype(np.float64), cv2.CV_64F, ksize=3)
    r_c = lap_r - np.mean(lap_r)
    f_c = lap_f - np.mean(lap_f)
    num = float(np.sum(r_c * f_c))
    den = float(np.sqrt(np.sum(r_c * r_c) * np.sum(f_c * f_c)))
    if den <= 1e-12:
        return float("nan")
    return num / den


def compute_cnr(img_01: np.ndarray, roi_mask: np.ndarray, bg_ring: np.ndarray) -> float:
    """Contrast-to-Noise Ratio: |mu_roi - mu_bg| / sqrt(var_roi + var_bg)."""
    r = img_01[roi_mask]
    b = img_01[bg_ring]
    if r.size < 5 or b.size < 5:
        return float("nan")
    den = float(np.sqrt(np.var(r) + np.var(b)))
    if den <= 1e-12:
        return float("nan")
    return abs(float(np.mean(r)) - float(np.mean(b))) / den


def add_gamma_speckle(img_01: np.ndarray, looks: float, rng: np.random.Generator) -> np.ndarray:
    """Corrupt reference scan with unit-mean multiplicative Gamma(L, 1/L) speckle."""
    noise = rng.gamma(shape=looks, scale=1.0 / looks, size=img_01.shape)
    return np.clip(img_01 * noise, 0.0, 1.0)


def float01_to_u8(img_01: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img_01 * 255.0), 0, 255).astype(np.uint8)


def plot_exp1_grid(
    examples: list[dict[str, Any]],
    noref_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create publication-ready Exp 1 visual grid + quantitative summary figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#111827", "axes.linewidth": 0.8})

    n_rows = len(examples)
    col_keys = [
        ("raw", "Raw"),
        ("lee", "Lee (5×5)"),
        ("frost", "Frost (5×5)"),
        ("srad", "SRAD"),
        ("despeckled", "Log-Wiener\n+Haar"),
        ("final", "Despeckle→\nCLAHE"),
    ]
    n_cols = len(col_keys)

    fig = plt.figure(figsize=(7.16, 1.35 * n_rows + 2.55), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(n_rows + 1, n_cols, height_ratios=[1.0] * n_rows + [1.28], hspace=0.35, wspace=0.06)

    for r_idx, ex in enumerate(examples):
        for c_idx, (key, title) in enumerate(col_keys):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.imshow(ex["images"][key], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
                sp.set_color("#111827")
            if r_idx == 0:
                ax.set_title(title, fontsize=7.6, fontweight="bold", pad=3)
            if c_idx == 0:
                ax.set_ylabel(ex["label"], fontsize=7.2, fontweight="bold")

    # Bottom row: (1) ENL comparison, (2) EPI comparison, (3) Synthetic PSNR (L=8)
    methods_short = [
        ("raw", "Raw", COLOR_NEUTRAL),
        ("lee", "Lee", COLOR_NEUTRAL),
        ("frost", "Frost", COLOR_NEUTRAL),
        ("srad", "SRAD", COLOR_NEUTRAL),
        ("despeckled", "LW+H", COLOR_BASE),
        ("final", "D→C", COLOR_PRIMARY),
        ("clahe_first", "C→D", COLOR_WARN),
    ]
    busi_nr = noref_df[noref_df["dataset"] == "ALL"].set_index("method")
    gs_bot = gs[n_rows, :].subgridspec(1, 3, wspace=0.38)

    ax_enl = fig.add_subplot(gs_bot[0, 0])
    vals_enl = [float(busi_nr.loc[k, "enl_mean"]) for k, _, _ in methods_short]
    cols_m = [c for _, _, c in methods_short]
    lbls_m = [l for _, l, _ in methods_short]
    ax_enl.bar(range(len(methods_short)), vals_enl, color=cols_m, width=0.68)
    ax_enl.set_xticks(range(len(methods_short)))
    ax_enl.set_xticklabels(lbls_m, fontsize=6.6, rotation=20)
    ax_enl.set_title("Mean ENL (↑, n=871)", fontsize=8.0, fontweight="bold")
    ax_enl.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax_enl.set_axisbelow(True)
    ax_enl.tick_params(axis="y", labelsize=6.8)
    ax_enl.spines["top"].set_visible(False)
    ax_enl.spines["right"].set_visible(False)

    ax_epi = fig.add_subplot(gs_bot[0, 1])
    vals_epi = [float(busi_nr.loc[k, "epi_mean"]) for k, _, _ in methods_short]
    ax_epi.bar(range(len(methods_short)), vals_epi, color=cols_m, width=0.68)
    ax_epi.set_xticks(range(len(methods_short)))
    ax_epi.set_xticklabels(lbls_m, fontsize=6.6, rotation=20)
    ax_epi.set_title("Mean EPI (↑, n=871)", fontsize=8.0, fontweight="bold")
    ax_epi.set_ylim(0, 1.08)
    ax_epi.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax_epi.set_axisbelow(True)
    ax_epi.tick_params(axis="y", labelsize=6.8)
    ax_epi.spines["top"].set_visible(False)
    ax_epi.spines["right"].set_visible(False)

    ax_psnr = fig.add_subplot(gs_bot[0, 2])
    s8 = synth_df[synth_df["looks"] == 8].set_index("method")
    s_methods = [
        ("noisy", "Noisy", COLOR_ALERT),
        ("lee", "Lee", COLOR_NEUTRAL),
        ("frost", "Frost", COLOR_NEUTRAL),
        ("srad", "SRAD", COLOR_NEUTRAL),
        ("despeckled", "LW+H", COLOR_BASE),
        ("final", "D→C", COLOR_PRIMARY),
        ("clahe_first", "C→D", COLOR_WARN),
    ]
    vals_psnr = [float(s8.loc[k, "psnr_mean"]) for k, _, _ in s_methods]
    ax_psnr.bar(range(len(s_methods)), vals_psnr, color=[c for _, _, c in s_methods], width=0.68)
    ax_psnr.set_xticks(range(len(s_methods)))
    ax_psnr.set_xticklabels([l for _, l, _ in s_methods], fontsize=6.6, rotation=20)
    ax_psnr.set_title("Synth PSNR dB (L=8)", fontsize=8.0, fontweight="bold")
    ax_psnr.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
    ax_psnr.set_axisbelow(True)
    ax_psnr.tick_params(axis="y", labelsize=6.8)
    ax_psnr.spines["top"].set_visible(False)
    ax_psnr.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.955, bottom=0.085)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def plot_exp2_order_ablation(
    sample_ex: dict[str, Any], per_scan_df: pd.DataFrame, out_path: Path
) -> None:
    """Create Exp 2 despeckle-order ablation figure (D->C vs C->D)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#111827", "axes.linewidth": 0.8})

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    raw = sample_ex["images"]["raw"]
    d2c = sample_ex["images"]["final"]
    c2d = sample_ex["images"]["clahe_first"]
    diff = np.abs(d2c - c2d)

    panels = [
        (axes[0, 0], raw, f"(a) Raw ({sample_ex['label']})", "gray", (0, 1)),
        (axes[0, 1], d2c, "(b) Despeckle → CLAHE", "gray", (0, 1)),
        (axes[0, 2], c2d, "(c) CLAHE → Despeckle", "gray", (0, 1)),
    ]
    for ax, img, title, cmap, (vmin, vmax) in panels:
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=8.4, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    im = axes[1, 0].imshow(diff, cmap="inferno", vmin=0.0, vmax=max(float(diff.max()), 0.05))
    axes[1, 0].set_title("(d) |D→C − C→D| Diff Map", fontsize=8.4, fontweight="bold")
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])
    cbar = fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.8)

    # Boxplots comparing ENL and EPI (paired over all 871 scans)
    for ax, col, title, ylabel in [
        (axes[1, 1], "enl", "(e) Paired ENL (n=871)", "ENL (log scale)"),
        (axes[1, 2], "cnr", "(f) Paired CNR (n=777)", "CNR"),
    ]:
        data_d = per_scan_df[per_scan_df["method"] == "final"][col].dropna()
        data_c = per_scan_df[per_scan_df["method"] == "clahe_first"][col].dropna()
        bp = ax.boxplot(
            [data_d.values, data_c.values],
            tick_labels=["D→C\n(Proposed)", "C→D\n(Inverted)"],
            patch_artist=True,
            showfliers=False,
            widths=0.52,
        )
        for patch, color in zip(bp["boxes"], [COLOR_PRIMARY, COLOR_WARN]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color("#111827")
            med.set_linewidth(1.3)
        if col == "enl":
            ax.set_yscale("log")
        ax.set_title(title, fontsize=8.4, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=7.8)
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", linestyle="--", color="#E5E7EB", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BimbaKaaval Stage 2: restoration & Exp 1/2 baselines.")
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--restored-dir", type=Path, default=Path("data/processed/restored"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--window", type=int, default=5, help="Local filter window size (default: 5)")
    parser.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clipLimit (default: 2.0)")
    parser.add_argument("--srad-iter", type=int, default=15, help="SRAD iteration count (default: 15)")
    parser.add_argument("--synth-per-group", type=int, default=20, help="Stratified scans per class/dataset for synthetic speckle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--json-summary", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.window < 3 or args.window % 2 == 0:
        print("Error: --window must be an odd integer >= 3", file=sys.stderr)
        return 2

    if not args.manifest.exists():
        print(f"ERROR: Missing manifest file: {args.manifest}", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(args.manifest, keep_default_na=False)
        kept = df[df["keep_for_eval"] == True].reset_index(drop=True)  # noqa: E712
        args.restored_dir.mkdir(parents=True, exist_ok=True)
        tables_dir = args.outputs_dir / "tables"
        figures_dir = args.outputs_dir / "figures"
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        # Pick 3 representative visual examples deterministically
        ex_specs = [
            ("BUSI Benign", kept[(kept["dataset"] == "BUSI") & (kept["orig_class"] == "benign")].iloc[0]["scan_id"]),
            ("BUSI Malignant", kept[(kept["dataset"] == "BUSI") & (kept["orig_class"] == "malignant")].iloc[0]["scan_id"]),
            ("BrEaST Lesion", kept[(kept["dataset"] == "BrEaST") & (kept["orig_class"] == "malignant")].iloc[0]["scan_id"]),
        ]
        ex_ids = {sid for _, sid in ex_specs}
        ex_cache: dict[str, dict[str, Any]] = {}

        per_scan_rows: list[dict[str, Any]] = []
        method_order = ["raw", "lee", "frost", "srad", "despeckled", "final", "clahe_first"]

        for _, row in tqdm(kept.iterrows(), total=len(kept), desc="Stage 2 restore", unit="scan"):
            scan_id = str(row["scan_id"])
            dataset = str(row["dataset"])
            orig_class = str(row["orig_class"])
            is_normal = bool(row["is_normal"])
            npz_path = Path(str(row["npz_path"]))

            with np.load(npz_path) as data:
                raw_u8 = data["img_raw_u8"]
                gt_mask_u8 = data["gt_mask_u8"]

            raw_01 = raw_u8.astype(np.float64) / 255.0
            lee_01 = lee_filter(raw_01, window=args.window)
            frost_01 = frost_filter(raw_01, window=args.window, damping=1.0)
            srad_01 = srad_filter(raw_01, n_iter=args.srad_iter, dt=0.15)
            despeckled_01, final_01 = restore_despeckle_first(
                raw_01, window=args.window, clip_limit=args.clahe_clip
            )
            clahe_first_01 = restore_clahe_first(
                raw_01, window=args.window, clip_limit=args.clahe_clip
            )

            # Save the 3 downstream-required images compactly
            np.savez_compressed(
                args.restored_dir / f"{scan_id}.npz",
                img_despeckled_u8=float01_to_u8(despeckled_01),
                img_final_u8=float01_to_u8(final_01),
                img_inv_clahe_first_u8=float01_to_u8(clahe_first_01),
            )

            imgs = {
                "raw": raw_01,
                "lee": lee_01,
                "frost": frost_01,
                "srad": srad_01,
                "despeckled": despeckled_01,
                "final": final_01,
                "clahe_first": clahe_first_01,
            }
            if scan_id in ex_ids:
                ex_cache[scan_id] = {"images": imgs}

            # Paired regions derived strictly from RAW + GT mask
            bg_mask = select_homogeneous_bg_mask(raw_01, gt_mask_u8, patch=16)
            roi_mask = gt_mask_u8 > 0
            has_lesion = (not is_normal) and (int(roi_mask.sum()) >= 5)
            cnr_ring = select_cnr_ring_mask(gt_mask_u8, guard_margin=4, ring_width=16) if has_lesion else None

            for m_key in method_order:
                m_img = imgs[m_key]
                enl = compute_enl(m_img, bg_mask)
                epi = 1.0 if m_key == "raw" else compute_epi(raw_01, m_img)
                cnr = compute_cnr(m_img, roi_mask, cnr_ring) if has_lesion and cnr_ring is not None else np.nan
                per_scan_rows.append(
                    {
                        "scan_id": scan_id,
                        "dataset": dataset,
                        "orig_class": orig_class,
                        "has_lesion": has_lesion,
                        "method": m_key,
                        "enl": enl,
                        "epi": epi,
                        "cnr": cnr,
                    }
                )

        per_scan_df = pd.DataFrame(per_scan_rows)
        per_scan_csv = tables_dir / "exp1_per_scan_metrics.csv"
        per_scan_df.to_csv(per_scan_csv, index=False)

        # Aggregate no-reference table (BUSI, BrEaST, ALL)
        agg_rows = []
        for scope_name, sub_df in [
            ("BUSI", per_scan_df[per_scan_df["dataset"] == "BUSI"]),
            ("BrEaST", per_scan_df[per_scan_df["dataset"] == "BrEaST"]),
            ("ALL", per_scan_df),
        ]:
            for m_key in method_order:
                mdf = sub_df[sub_df["method"] == m_key]
                agg_rows.append(
                    {
                        "dataset": scope_name,
                        "method": m_key,
                        "n_scans": int(len(mdf)),
                        "n_lesions": int(mdf["has_lesion"].sum()),
                        "enl_mean": round(float(mdf["enl"].mean()), 4),
                        "enl_median": round(float(mdf["enl"].median()), 4),
                        "enl_std": round(float(mdf["enl"].std()), 4),
                        "epi_mean": round(float(mdf["epi"].mean()), 4),
                        "epi_std": round(float(mdf["epi"].std()), 4),
                        "cnr_mean": round(float(mdf["cnr"].mean()), 4),
                        "cnr_std": round(float(mdf["cnr"].std()), 4),
                    }
                )
        noref_df = pd.DataFrame(agg_rows)
        noref_csv = tables_dir / "exp1_despeckle_noref.csv"
        noref_df.to_csv(noref_csv, index=False)

        # Synthetic multiplicative Gamma speckle benchmark (L in {4, 8, 16})
        rng = np.random.default_rng(args.seed)
        synth_ids = []
        for ds, cls_list in [("BUSI", ["normal", "benign", "malignant"]), ("BrEaST", ["benign", "malignant"])]:
            for cls_name in cls_list:
                pool = kept[(kept["dataset"] == ds) & (kept["orig_class"] == cls_name)]["scan_id"].tolist()
                k = min(args.synth_per_group, len(pool))
                chosen = rng.choice(pool, size=k, replace=False).tolist()
                synth_ids.extend(chosen)

        synth_rows: list[dict[str, Any]] = []
        for looks in (4, 8, 16):
            for sid in tqdm(synth_ids, desc=f"Synthetic L={looks}", unit="scan"):
                with np.load(Path("data/processed") / f"{sid}.npz") as data:
                    ref_01 = data["img_raw_u8"].astype(np.float64) / 255.0
                noisy_01 = add_gamma_speckle(ref_01, looks=float(looks), rng=rng)
                cand_desp, cand_final = restore_despeckle_first(
                    noisy_01, window=args.window, clip_limit=args.clahe_clip
                )
                cand_map = {
                    "noisy": noisy_01,
                    "lee": lee_filter(noisy_01, window=args.window),
                    "frost": frost_filter(noisy_01, window=args.window, damping=1.0),
                    "srad": srad_filter(noisy_01, n_iter=args.srad_iter, dt=0.15),
                    "despeckled": cand_desp,
                    "final": cand_final,
                    "clahe_first": restore_clahe_first(
                        noisy_01, window=args.window, clip_limit=args.clahe_clip
                    ),
                }
                for m_key, m_img in cand_map.items():
                    psnr_v = float(peak_signal_noise_ratio(ref_01, m_img, data_range=1.0))
                    ssim_v = float(structural_similarity(ref_01, m_img, data_range=1.0))
                    synth_rows.append(
                        {"looks": looks, "scan_id": sid, "method": m_key, "psnr": psnr_v, "ssim": ssim_v}
                    )

        synth_raw_df = pd.DataFrame(synth_rows)
        synth_df = (
            synth_raw_df.groupby(["looks", "method"], as_index=False)
            .agg(
                n_scans=("scan_id", "count"),
                psnr_mean=("psnr", "mean"),
                psnr_std=("psnr", "std"),
                ssim_mean=("ssim", "mean"),
                ssim_std=("ssim", "std"),
            )
            .round(4)
        )
        synth_csv = tables_dir / "exp1_despeckle_synthetic.csv"
        synth_df.to_csv(synth_csv, index=False)

        exp1_fig = figures_dir / "exp1_despeckle_grid.png"
        exp2_fig = figures_dir / "exp2_order_ablation.png"
        if not args.skip_plots:
            examples = [
                {"label": lbl, "images": ex_cache[sid]["images"]}
                for lbl, sid in ex_specs
                if sid in ex_cache
            ]
            plot_exp1_grid(examples, noref_df, synth_df, exp1_fig)
            plot_exp2_order_ablation(examples[1], per_scan_df, exp2_fig)

        # Quick paired summary D->C vs C->D
        all_nr = noref_df[noref_df["dataset"] == "ALL"].set_index("method")
        synth_l8 = synth_df[synth_df["looks"] == 8].set_index("method")

        summary = {
            "stage": "stage2_restore",
            "status": "ok",
            "exit_code": 0,
            "warnings": [],
            "error": None,
            "counts": {
                "restored_scans": len(kept),
                "lesion_scans_cnr": int(per_scan_df[per_scan_df["method"] == "raw"]["has_lesion"].sum()),
                "synthetic_subset_scans": len(synth_ids),
                "params": {
                    "window": args.window,
                    "clahe_clip": args.clahe_clip,
                    "srad_iter": args.srad_iter,
                    "homo_eps": HOMO_EPS,
                    "seed": args.seed,
                },
                "noref_all_summary": all_nr[["enl_mean", "enl_median", "epi_mean", "cnr_mean"]].to_dict(orient="index"),
                "synthetic_L8_summary": synth_l8[["psnr_mean", "ssim_mean"]].to_dict(orient="index"),
            },
            "artifacts": {
                "restored_dir": args.restored_dir.as_posix(),
                "noref_csv": noref_csv.as_posix(),
                "synthetic_csv": synth_csv.as_posix(),
                "per_scan_csv": per_scan_csv.as_posix(),
                "exp1_figure": exp1_fig.as_posix() if not args.skip_plots else None,
                "exp2_figure": exp2_fig.as_posix() if not args.skip_plots else None,
            },
        }
        summary_path = args.outputs_dir / "stage2_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if args.json_summary:
            print(json.dumps(summary, indent=2))
        else:
            print("=== Stage 2 Restore & Exp 1/2 Baselines Complete ===")
            print(f"Restored shards saved: {len(kept)} -> {args.restored_dir}")
            print("\nNo-Reference Metrics (ALL n=871, lesions n=777):")
            print(noref_df[noref_df["dataset"] == "ALL"][["method", "enl_mean", "enl_median", "epi_mean", "cnr_mean"]].to_string(index=False))
            print(f"\nSynthetic Gamma Speckle Metrics (n={len(synth_ids)} stratified scans, L=8):")
            print(synth_df[synth_df["looks"] == 8][["method", "psnr_mean", "ssim_mean"]].to_string(index=False))
            if not args.skip_plots:
                print(f"\nFigures saved: {exp1_fig}, {exp2_fig}")
        return 0
    except Exception as exc:
        err_payload = {
            "stage": "stage2_restore",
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
