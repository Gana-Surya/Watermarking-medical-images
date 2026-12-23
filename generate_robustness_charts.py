"""Generate Publication-Quality 300-DPI Robustness Charts & Visual Attack Grid.

Reads verified results strictly from:
  - outputs/attack_evaluation/attack_results_summary.csv
  - outputs/attack_evaluation/attack_evaluation_metadata.json
  - outputs/watermarked/Te-gl_0067_watermarked.png (and baseline files)

Outputs (saved to outputs/attack_evaluation/charts/ and synced to research_paper/figures/):
  1. ssim_by_attack.png
  2. ber_by_attack.png
  3. nc_by_attack.png
  4. verification_success_rate.png
  5. rotation_cropping_alignment_comparison.png
  6. attack_visual_examples.png
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from attack_simulation import (
    align_cropped_image,
    align_rotated_image,
    apply_cropping,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_median_filtering,
    apply_rotation,
    apply_salt_and_pepper_noise,
)
from src.extract_watermark import extract_watermark

PROJECT_DIR = Path(__file__).resolve().parent
EVAL_DIR = PROJECT_DIR / "outputs" / "attack_evaluation"
CHART_DIR = EVAL_DIR / "charts"
RP_FIG_DIR = PROJECT_DIR / "research_paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

ATTACK_ORDER = [
    "Gaussian Noise",
    "Salt-and-Pepper Noise",
    "JPEG Compression",
    "Image Rotation",
    "Image Cropping",
    "Median Filtering",
]

COLORS = {
    "Gaussian Noise": "#C0392B",
    "Salt-and-Pepper Noise": "#E67E22",
    "JPEG Compression": "#1F77B4",
    "Image Rotation": "#8E44AD",
    "Image Cropping": "#16A085",
    "Median Filtering": "#2C3E50",
    "aligned": "#27AE60",
    "direct": "#C0392B",
}


def _save(fig: plt.Figure, filename: str):
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    RP_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out1 = CHART_DIR / filename
    out2 = RP_FIG_DIR / filename
    fig.savefig(out1, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out2, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out1}")


def plot_metric_grid(df: pd.DataFrame, metric_col: str, std_col: str | None, ylabel: str, suptitle: str, filename: str, ylim=None, ref_line=None):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))
    axes = axes.ravel()

    base_row = df[df["attack_type"] == "No Attack (Baseline)"]
    base_val = float(base_row[metric_col].iloc[0]) if len(base_row) and pd.notna(base_row[metric_col].iloc[0]) else None

    for ax, atk in zip(axes, ATTACK_ORDER):
        sub = df[df["attack_type"] == atk].copy()
        direct = sub[sub["alignment_mode"] == "direct"]
        aligned = sub[sub["alignment_mode"] == "aligned"]

        x_d = np.arange(len(direct))
        labels = list(direct["parameter_label"])
        y_d = direct[metric_col].to_numpy(dtype=float)

        if len(aligned) > 0:
            ax.plot(x_d, y_d, marker="o", linewidth=2.0, markersize=6, color=COLORS["direct"], label="Direct (unaligned)")
            if std_col and std_col in direct.columns:
                s_d = direct[std_col].fillna(0).to_numpy(dtype=float)
                ax.fill_between(x_d, y_d - s_d, y_d + s_d, color=COLORS["direct"], alpha=0.12)
            y_a = aligned[metric_col].to_numpy(dtype=float)
            ax.plot(x_d, y_a, marker="s", linewidth=2.0, markersize=6, linestyle="-", color=COLORS["aligned"], label="Aligned")
            if std_col and std_col in aligned.columns:
                s_a = aligned[std_col].fillna(0).to_numpy(dtype=float)
                ax.fill_between(x_d, y_a - s_a, y_a + s_a, color=COLORS["aligned"], alpha=0.14)
        else:
            ax.plot(x_d, y_d, marker="o", linewidth=2.2, markersize=6.5, color=COLORS[atk], label="Direct")
            if std_col and std_col in direct.columns:
                s_d = direct[std_col].fillna(0).to_numpy(dtype=float)
                ax.fill_between(x_d, y_d - s_d, y_d + s_d, color=COLORS[atk], alpha=0.14)

        if base_val is not None:
            ax.axhline(base_val, color="#555555", linestyle=":", linewidth=1.2, label=f"Baseline ({base_val:.3f})")
        if ref_line is not None:
            rv, rlabel = ref_line
            ax.axhline(rv, color="#B7950B", linestyle="--", linewidth=1.1, label=rlabel)

        ax.set_xticks(x_d)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
        ax.set_title(atk)
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.legend(fontsize=7.5, loc="best", framealpha=0.92)

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, filename)


def plot_verification_success_rates(df: pd.DataFrame, meta: dict):
    n_emb = meta["embedding_status_counts"].get("OK", 0)
    n_tot = meta["total_dataset_images"]
    nc_thr = meta.get("nc_threshold", 0.80)
    ber_thr = meta.get("ber_threshold_pct", 20.0)

    sub = df[df["attack_type"] != "No Attack (Baseline)"].copy()
    sub["short_label"] = sub.apply(
        lambda r: (
            f"{r['attack_type'].replace('Salt-and-Pepper Noise', 'S&P').replace('Gaussian Noise', 'Gauss').replace('JPEG Compression', 'JPEG').replace('Image Rotation', 'Rot').replace('Image Cropping', 'Crop').replace('Median Filtering', 'Med')} "
            f"{r['parameter_label']}"
            + (f" [{r['alignment_mode'][:3]}]" if r["alignment_mode"] in {"direct", "aligned"} and r["attack_type"] in {"Image Rotation", "Image Cropping"} else "")
        ),
        axis=1,
    )

    y = np.arange(len(sub))
    emb_rate = sub["verification_success_rate_among_embedded_pct"].to_numpy(dtype=float)
    tot_rate = sub["verification_success_rate_overall_pct"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11.5, max(7.5, 0.34 * len(sub))))
    bar_h = 0.38
    ax.barh(y - bar_h / 2, emb_rate, height=bar_h, color="#1F77B4", label=f"Among Embedded MRIs (n = {n_emb})")
    ax.barh(y + bar_h / 2, tot_rate, height=bar_h, color="#7FB3D5", label=f"Of Full Test Set (N = {n_tot})")

    for i, (e, t) in enumerate(zip(emb_rate, tot_rate)):
        ax.text(e + 1.0, i - bar_h / 2, f"{e:.1f}%", va="center", fontsize=7.0, color="#154360")
        ax.text(t + 1.0, i + bar_h / 2, f"{t:.1f}%", va="center", fontsize=7.0, color="#2E86C1")

    ax.set_yticks(y)
    ax.set_yticklabels(sub["short_label"], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Verification Success Rate (%)")
    ax.set_title(
        f"Watermark Verification Success Rate Across All Attacks & Severities\n"
        f"(Threshold: NC ≥ {nc_thr:.2f} & BER ≤ {ber_thr:.1f}% | Failed embeddings retained in N = {n_tot} denominator)",
        fontsize=11.5, fontweight="bold"
    )
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    fig.tight_layout()
    _save(fig, "verification_success_rate.png")


def plot_alignment_comparison(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    for col_idx, atk in enumerate(["Image Rotation", "Image Cropping"]):
        sub = df[df["attack_type"] == atk]
        d = sub[sub["alignment_mode"] == "direct"]
        a = sub[sub["alignment_mode"] == "aligned"]
        x = np.arange(len(d))
        w = 0.36
        labels = list(d["parameter_label"])

        # Top row: BER (%)
        ax_b = axes[0, col_idx]
        b1 = ax_b.bar(x - w / 2, d["mean_ber_percent"], width=w, color=COLORS["direct"], label="Direct (unaligned)")
        b2 = ax_b.bar(x + w / 2, a["mean_ber_percent"], width=w, color=COLORS["aligned"], label="Aligned")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax_b.set_title(f"{atk} — Mean BER (%)")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(labels)
        ax_b.set_ylabel("Mean BER (%)")
        ax_b.set_ylim(0, 62)
        ax_b.legend(fontsize=8)

        # Bottom row: NC
        ax_n = axes[1, col_idx]
        n1 = ax_n.bar(x - w / 2, d["mean_nc"], width=w, color=COLORS["direct"], label="Direct (unaligned)")
        n2 = ax_n.bar(x + w / 2, a["mean_nc"], width=w, color=COLORS["aligned"], label="Aligned")
        ax_n.axhline(0.80, color="#B7950B", linestyle="--", linewidth=1.1, label="Threshold (0.80)")
        for bars in (n1, n2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax_n.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.3)
        ax_n.set_title(f"{atk} — Mean NC")
        ax_n.set_xticks(x)
        ax_n.set_xticklabels(labels)
        ax_n.set_ylabel("Mean NC")
        ax_n.set_ylim(0, 1.15)
        ax_n.legend(fontsize=8, loc="lower left")

    fig.suptitle("Geometric Synchronization Impact: Direct vs. Aligned Extraction", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "rotation_cropping_alignment_comparison.png")


def plot_visual_examples():
    orig_path = PROJECT_DIR / "data" / "processed_mri" / "Testing" / "glioma" / "Te-gl_0067.png"
    wm_img_path = PROJECT_DIR / "outputs" / "watermarked" / "Te-gl_0067_watermarked.png"
    roi_path = PROJECT_DIR / "outputs" / "roi_masks" / "Te-gl_0067_roi.npy"
    brain_path = PROJECT_DIR / "outputs" / "brain_masks" / "Te-gl_0067.png"
    wm_path = PROJECT_DIR / "outputs" / "watermark" / "binary_watermark.npy"

    orig = cv2.imread(str(orig_path), cv2.IMREAD_GRAYSCALE)
    wm_img = cv2.imread(str(wm_img_path), cv2.IMREAD_GRAYSCALE)
    roi = np.load(roi_path)
    brain = cv2.imread(str(brain_path), cv2.IMREAD_GRAYSCALE)
    orig_wm = np.load(wm_path)

    samples = [
        ("Original MRI", orig, orig_wm),
        ("Watermarked", wm_img, None),
        ("Gauss (var=0.005)", apply_gaussian_noise(wm_img, 0.005), None),
        ("S&P (d=0.03)", apply_salt_and_pepper_noise(wm_img, 0.03), None),
        ("JPEG (QF=70)", apply_jpeg_compression(wm_img, 70), None),
        ("Rot 10° (direct)", apply_rotation(wm_img, 10), None),
        ("Rot 10° (aligned)", align_rotated_image(apply_rotation(wm_img, 10), 10), None),
        ("Crop 20% (direct)", apply_cropping(wm_img, 20, mode="resize"), None),
        ("Crop 20% (aligned)", align_cropped_image(wm_img, 20), None),
        ("Median (3×3)", apply_median_filtering(wm_img, 3), None),
    ]

    fig, axes = plt.subplots(2, len(samples), figsize=(17.5, 4.2))
    for col, (title, img, forced_wm) in enumerate(samples):
        axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(title, fontsize=8.0, fontweight="bold")
        axes[0, col].axis("off")

        if forced_wm is not None:
            ext = forced_wm
            sub_title = "Orig WM"
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                ext = extract_watermark(img.copy(), roi.copy(), brain.copy(), save=False)["extracted_watermark"]
            ber = 100.0 * float(np.mean(ext != orig_wm))
            sub_title = f"BER={ber:.1f}%"

        axes[1, col].imshow(ext * 255, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[1, col].set_title(sub_title, fontsize=7.6)
        axes[1, col].axis("off")

    fig.suptitle("Representative Attacked Brain MRI Images (Te-gl_0067) and Extracted 32×32 Watermarks", fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "attack_visual_examples.png")


def main():
    summary_csv = EVAL_DIR / "attack_results_summary.csv"
    meta_json = EVAL_DIR / "attack_evaluation_metadata.json"
    if not summary_csv.exists():
        raise FileNotFoundError(f"Summary CSV not found: {summary_csv}. Run run_attack_evaluation.py first.")

    df = pd.read_csv(summary_csv)
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    n_emb = meta["embedding_status_counts"].get("OK", 0)

    plot_metric_grid(
        df, "mean_ssim", "std_ssim",
        ylabel="Mean SSIM (orig vs attacked)",
        suptitle=f"Structural Similarity (SSIM) Under Six Attacks — Mean ± 1 SD (n = {n_emb} embedded MRIs)",
        filename="ssim_by_attack.png",
        ylim=(0.0, 1.08),
    )
    plot_metric_grid(
        df, "mean_ber_percent", "std_ber_percent",
        ylabel="Mean BER (%)",
        suptitle=f"Bit Error Rate (BER %) Under Six Attacks — Mean ± 1 SD (n = {n_emb} embedded MRIs)",
        filename="ber_by_attack.png",
        ylim=(-2, 62),
        ref_line=(20.0, "Verify thr (20%)"),
    )
    plot_metric_grid(
        df, "mean_nc", "std_nc",
        ylabel="Mean NC",
        suptitle=f"Normalized Correlation (NC) Under Six Attacks — Mean ± 1 SD (n = {n_emb} embedded MRIs)",
        filename="nc_by_attack.png",
        ylim=(0.0, 1.09),
        ref_line=(0.80, "Verify thr (0.80)"),
    )
    plot_verification_success_rates(df, meta)
    plot_alignment_comparison(df)
    plot_visual_examples()
    print("All robustness charts generated successfully!")


if __name__ == "__main__":
    main()
