"""Attack Simulation & Watermark Robustness Evaluation Module.

Project: Explainable Medical Image Watermarking for Brain MRI Images
         Using DCT-DWT-Based Watermarking and CNN-Based Classification

This module evaluates the robustness of the existing DWT-DCT-QIM watermarking
pipeline against six standard image-processing and geometric attacks:
  1. Gaussian Noise        (variance: 0.001, 0.005, 0.01, 0.02)
  2. Salt-and-Pepper Noise (density:  0.01, 0.03, 0.05, 0.10)
  3. JPEG Compression      (quality:  90, 70, 50, 30)
  4. Image Rotation        (angle:    5, 10, 15, 30 degrees)
  5. Image Cropping        (percent:  5%, 10%, 20%, 30% area cropped)
  6. Median Filtering      (kernel:   3x3, 5x5, 7x7)

Design Guarantees:
  - Every attack operates independently on a copy of the watermarked MRI.
  - Original MRI, watermarked MRI, and original watermark are NEVER modified.
  - Watermark extraction strictly reuses src.extract_watermark.extract_watermark.
  - Watermark verification strictly reuses src.verify_watermark.verify_watermark.
  - For geometric attacks (Rotation and Cropping), both DIRECT extraction
    (unaligned) and ALIGNED extraction (after known inverse-rotation /
    original-coordinate canvas placement) are computed and reported separately.
  - Failed extractions and embedding failures are tracked explicitly and never
    silently dropped from evaluation denominators.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from src.extract_watermark import extract_watermark as _existing_extract_watermark
from src.verify_watermark import verify_watermark as _existing_verify_watermark


# =========================================================
# 1. EXPERIMENTAL ATTACK CONFIGURATION
# =========================================================

DEFAULT_SEED = 42

# Default verification threshold on Normalized Correlation (NC)
# (BER_percent <= 20.0 corresponds roughly to >= 80% bit accuracy)
DEFAULT_NC_THRESHOLD = 0.80
DEFAULT_BER_THRESHOLD_PCT = 20.0

ATTACK_PARAMS: Dict[str, List[Any]] = {
    "Gaussian Noise": [0.001, 0.005, 0.01, 0.02],          # variance on [0, 1] scale
    "Salt-and-Pepper Noise": [0.01, 0.03, 0.05, 0.10],     # total corrupted pixel fraction
    "JPEG Compression": [90, 70, 50, 30],                  # JPEG quality factor (1-100)
    "Image Rotation": [5, 10, 15, 30],                     # degrees counter-clockwise
    "Image Cropping": [5, 10, 20, 30],                     # percentage of image area removed
    "Median Filtering": [3, 5, 7],                         # square kernel side length
}

GEOMETRIC_ATTACKS = {"Image Rotation", "Image Cropping"}

PARAM_LABELS: Dict[str, str] = {
    "Gaussian Noise": "Variance",
    "Salt-and-Pepper Noise": "Density",
    "JPEG Compression": "Quality",
    "Image Rotation": "Angle (deg)",
    "Image Cropping": "Crop Area (%)",
    "Median Filtering": "Kernel Size",
}


def format_param(attack_type: str, param: Any) -> str:
    """Format an attack parameter cleanly for tables and plots."""
    if attack_type == "Gaussian Noise":
        return f"var={float(param):.3g}"
    if attack_type == "Salt-and-Pepper Noise":
        return f"d={float(param):.2f}"
    if attack_type == "JPEG Compression":
        return f"QF={int(param)}"
    if attack_type == "Image Rotation":
        return f"{float(param):g}°"
    if attack_type == "Image Cropping":
        return f"{float(param):g}%"
    if attack_type == "Median Filtering":
        k = int(param)
        return f"{k}x{k}"
    return str(param)


# =========================================================
# 2. INPUT VALIDATION HELPER
# =========================================================

def _prepare_uint8_gray(image: np.ndarray) -> np.ndarray:
    """Validate and return a writable uint8 2D copy of a grayscale image."""
    if image is None:
        raise ValueError("Input image cannot be None.")
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Input image is empty.")
    if not np.isfinite(arr).all():
        raise ValueError("Input image contains NaN or Inf values.")
    return np.clip(np.round(arr), 0, 255).astype(np.uint8).copy()


def _prepare_binary_watermark(watermark: np.ndarray) -> np.ndarray:
    """Validate and return a binary (0/1) uint8 copy of a watermark."""
    if watermark is None:
        raise ValueError("Watermark cannot be None.")
    wm = np.asarray(watermark)
    if wm.ndim != 2 or wm.size == 0:
        raise ValueError(f"Watermark must be a non-empty 2D array, got {wm.shape}.")
    return (wm > 0).astype(np.uint8).copy()


# =========================================================
# 3. SIX INDEPENDENT ATTACK IMPLEMENTATIONS
# =========================================================

def apply_gaussian_noise(
    watermarked_mri: np.ndarray,
    variance: float = 0.005,
    mean: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Add zero-mean additive Gaussian noise with variance defined on [0, 1]."""
    if variance < 0:
        raise ValueError(f"Gaussian noise variance must be >= 0, got {variance}.")
    base = _prepare_uint8_gray(watermarked_mri).astype(np.float64) / 255.0
    rng = np.random.default_rng(seed)
    sigma = float(np.sqrt(variance))
    noise = rng.normal(loc=mean, scale=sigma, size=base.shape)
    noisy = np.clip(base + noise, 0.0, 1.0)
    return np.clip(np.round(noisy * 255.0), 0, 255).astype(np.uint8)


def apply_salt_and_pepper_noise(
    watermarked_mri: np.ndarray,
    density: float = 0.03,
    salt_ratio: float = 0.5,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Apply Salt-and-Pepper impulse noise with total fraction `density`."""
    if not (0.0 <= density <= 1.0):
        raise ValueError(f"Salt-and-pepper density must be in [0, 1], got {density}.")
    if not (0.0 <= salt_ratio <= 1.0):
        raise ValueError(f"salt_ratio must be in [0, 1], got {salt_ratio}.")
    attacked = _prepare_uint8_gray(watermarked_mri)
    if density == 0.0:
        return attacked
    rng = np.random.default_rng(seed)
    total_pixels = attacked.size
    num_corrupt = int(np.round(density * total_pixels))
    num_salt = int(np.round(num_corrupt * salt_ratio))
    num_pepper = num_corrupt - num_salt

    perm = rng.permutation(total_pixels)
    flat = attacked.ravel()
    if num_salt > 0:
        flat[perm[:num_salt]] = 255
    if num_pepper > 0:
        flat[perm[num_salt:num_salt + num_pepper]] = 0
    return attacked


def apply_jpeg_compression(
    watermarked_mri: np.ndarray,
    quality: int = 70,
) -> np.ndarray:
    """Apply in-memory lossy JPEG compression at quality factor QF (1..100)."""
    q = int(quality)
    if not (1 <= q <= 100):
        raise ValueError(f"JPEG quality must be in [1, 100], got {q}.")
    attacked = _prepare_uint8_gray(watermarked_mri)
    ok, encoded = cv2.imencode(
        ".jpg",
        attacked,
        [int(cv2.IMWRITE_JPEG_QUALITY), q],
    )
    if not ok:
        raise RuntimeError(f"JPEG encoding failed at quality={q}.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None or decoded.shape != attacked.shape:
        raise RuntimeError(f"JPEG decoding failed or shape mismatch at quality={q}.")
    return decoded.copy()


def apply_rotation(
    watermarked_mri: np.ndarray,
    angle: float = 5.0,
    border_value: int = 0,
) -> np.ndarray:
    """Rotate image counter-clockwise around its center, keeping (H, W) size."""
    attacked = _prepare_uint8_gray(watermarked_mri)
    h, w = attacked.shape
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    rotated = cv2.warpAffine(
        attacked,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=int(border_value),
    )
    return rotated.copy()


def align_rotated_image(
    rotated_mri: np.ndarray,
    angle: float,
    border_value: int = 0,
) -> np.ndarray:
    """Geometrically re-align a rotated image by applying inverse rotation (-angle).

    Note: Pixels rotated outside the image frame during the attack cannot be
    recovered; border pixels are filled with `border_value`.
    """
    return apply_rotation(rotated_mri, angle=-float(angle), border_value=border_value)


def _crop_bounds(height: int, width: int, crop_percent: float) -> Tuple[int, int, int, int]:
    """Compute centered crop bounding box (y0, y1, x0, x1) removing `crop_percent`% of area."""
    if not (0.0 <= crop_percent < 100.0):
        raise ValueError(f"Crop percentage must be in [0, 100), got {crop_percent}.")
    keep_scale = float(np.sqrt(1.0 - float(crop_percent) / 100.0))
    crop_h = max(4, int(np.round(height * keep_scale)))
    crop_w = max(4, int(np.round(width * keep_scale)))
    y0 = (height - crop_h) // 2
    x0 = (width - crop_w) // 2
    return y0, y0 + crop_h, x0, x0 + crop_w


def apply_cropping(
    watermarked_mri: np.ndarray,
    crop_percent: float = 10.0,
    mode: str = "resize",
    fill_value: int = 0,
) -> np.ndarray:
    """Apply centered image cropping removing `crop_percent`% of total image area.

    Parameters
    ----------
    mode : {"resize", "zero_pad"}
        - "resize":   Crop the central region and resize back to (H, W).
                      Represents an unaligned crop-and-resize attack (direct).
        - "zero_pad": Keep the central region at its exact original coordinates
                      and fill removed outer borders with `fill_value` (aligned).
    """
    attacked = _prepare_uint8_gray(watermarked_mri)
    h, w = attacked.shape
    y0, y1, x0, x1 = _crop_bounds(h, w, crop_percent)
    if mode == "zero_pad":
        canvas = np.full((h, w), int(fill_value), dtype=np.uint8)
        canvas[y0:y1, x0:x1] = attacked[y0:y1, x0:x1]
        return canvas
    if mode == "resize":
        cropped = attacked[y0:y1, x0:x1].copy()
        resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        return resized.copy()
    raise ValueError(f"Unsupported cropping mode: {mode!r}. Use 'resize' or 'zero_pad'.")


def align_cropped_image(
    watermarked_mri: np.ndarray,
    crop_percent: float,
    fill_value: int = 0,
) -> np.ndarray:
    """Return the spatially synchronized cropped MRI (zero-padded at original coordinates)."""
    return apply_cropping(
        watermarked_mri,
        crop_percent=crop_percent,
        mode="zero_pad",
        fill_value=fill_value,
    )


def apply_median_filtering(
    watermarked_mri: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """Apply 2D median filtering with odd square kernel size (e.g., 3, 5, 7)."""
    k = int(kernel_size)
    if k < 3 or k % 2 == 0:
        raise ValueError(f"Median filter kernel size must be an odd integer >= 3, got {k}.")
    attacked = _prepare_uint8_gray(watermarked_mri)
    return cv2.medianBlur(attacked, k).copy()


def apply_attack(
    watermarked_mri: np.ndarray,
    attack_type: str,
    param: Any,
    seed: int = DEFAULT_SEED,
    crop_mode: str = "resize",
) -> np.ndarray:
    """Dispatch helper that applies the requested attack on a copy of the MRI."""
    if attack_type == "Gaussian Noise":
        return apply_gaussian_noise(watermarked_mri, variance=float(param), seed=seed)
    if attack_type == "Salt-and-Pepper Noise":
        return apply_salt_and_pepper_noise(watermarked_mri, density=float(param), seed=seed)
    if attack_type == "JPEG Compression":
        return apply_jpeg_compression(watermarked_mri, quality=int(param))
    if attack_type == "Image Rotation":
        return apply_rotation(watermarked_mri, angle=float(param))
    if attack_type == "Image Cropping":
        return apply_cropping(watermarked_mri, crop_percent=float(param), mode=crop_mode)
    if attack_type == "Median Filtering":
        return apply_median_filtering(watermarked_mri, kernel_size=int(param))
    raise ValueError(f"Unknown attack type: {attack_type!r}.")


# =========================================================
# 4. METRICS & SINGLE-ATTACK EVALUATION
# =========================================================

def _compute_image_metrics(original_mri: np.ndarray, test_mri: np.ndarray) -> Tuple[float, float, float]:
    """Compute (MSE, PSNR_dB, SSIM) between original and attacked/watermarked MRI."""
    orig = _prepare_uint8_gray(original_mri)
    test = _prepare_uint8_gray(test_mri)
    if orig.shape != test.shape:
        raise ValueError(f"Image shape mismatch: {orig.shape} vs {test.shape}.")
    diff = orig.astype(np.float64) - test.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
    ssim = float(structural_similarity(orig, test, data_range=255))
    return mse, psnr, ssim


def _evaluate_extraction_from_image(
    original_mri: np.ndarray,
    eval_mri: np.ndarray,
    roi_mask: np.ndarray,
    brain_mask: np.ndarray,
    original_watermark: np.ndarray,
    attack_type: str,
    param: Any,
    alignment_mode: str,
    nc_threshold: float = DEFAULT_NC_THRESHOLD,
    ber_threshold_pct: float = DEFAULT_BER_THRESHOLD_PCT,
) -> Dict[str, Any]:
    """Run existing extractor & verifier on one image and return a structured record."""
    mse, psnr, ssim = _compute_image_metrics(original_mri, eval_mri)
    orig_wm = _prepare_binary_watermark(original_watermark)

    record: Dict[str, Any] = {
        "attack_type": attack_type,
        "parameter": param,
        "parameter_label": format_param(attack_type, param),
        "alignment_mode": alignment_mode,
        "attacked_image": eval_mri,
        "extracted_watermark": None,
        "mse_orig_vs_attacked": mse,
        "psnr_orig_vs_attacked_db": psnr,
        "ssim_orig_vs_attacked": ssim,
        "nc": np.nan,
        "ber_percent": np.nan,
        "ber_fraction": np.nan,
        "bit_accuracy_percent": np.nan,
        "total_bits": int(orig_wm.size),
        "matching_bits": np.nan,
        "incorrect_bits": np.nan,
        "exact_recovery": False,
        "verification_passed": False,
        "verification_status": "EXTRACTION_FAILED",
        "extraction_status": "FAILED",
        "nc_threshold": float(nc_threshold),
        "ber_threshold_pct": float(ber_threshold_pct),
        "error_message": "",
    }

    try:
        # Suppress verbose stdout from legacy print statements inside extract/verify
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            ext_res = _existing_extract_watermark(
                watermarked_mri=eval_mri.copy(),
                roi_mask=roi_mask.copy(),
                brain_mask=brain_mask.copy(),
                save=False,
            )
            extracted_wm = ext_res["extracted_watermark"]
            ver_res = _existing_verify_watermark(
                original=orig_wm.copy(),
                extracted=extracted_wm.copy(),
            )

        nc = float(ver_res["nc"])
        ber_pct = float(ver_res["bit_error_rate"])
        bit_acc = float(ver_res["bit_accuracy"])
        exact = bool(ver_res["perfect_recovery"])
        passed = bool((nc >= nc_threshold) and (ber_pct <= ber_threshold_pct))

        record.update({
            "extracted_watermark": extracted_wm.copy(),
            "nc": nc,
            "ber_percent": ber_pct,
            "ber_fraction": ber_pct / 100.0,
            "bit_accuracy_percent": bit_acc,
            "matching_bits": int(ver_res["matching_bits"]),
            "incorrect_bits": int(ver_res["incorrect_bits"]),
            "exact_recovery": exact,
            "verification_passed": passed,
            "verification_status": "VERIFIED" if passed else "FAILED",
            "extraction_status": "OK",
        })
    except Exception as exc:
        record["error_message"] = str(exc)

    return record


def evaluate_single_attack(
    original_mri: np.ndarray,
    watermarked_mri: np.ndarray,
    roi_mask: np.ndarray,
    brain_mask: np.ndarray,
    original_watermark: np.ndarray,
    attack_type: str,
    param: Any,
    seed: int = DEFAULT_SEED,
    include_aligned: bool = True,
    nc_threshold: float = DEFAULT_NC_THRESHOLD,
    ber_threshold_pct: float = DEFAULT_BER_THRESHOLD_PCT,
) -> List[Dict[str, Any]]:
    """Apply a single attack independently and evaluate extraction.

    Returns a list of result dicts:
      - 1 item ('direct') for non-geometric attacks
      - 2 items ('direct', 'aligned') for Rotation and Cropping when include_aligned=True
    """
    orig = _prepare_uint8_gray(original_mri)
    wm_img = _prepare_uint8_gray(watermarked_mri)
    roi = np.asarray(roi_mask).copy()
    brain = np.asarray(brain_mask).copy()
    orig_wm = _prepare_binary_watermark(original_watermark)

    results: List[Dict[str, Any]] = []

    if attack_type == "Image Rotation":
        direct_img = apply_rotation(wm_img, angle=float(param))
        results.append(_evaluate_extraction_from_image(
            orig, direct_img, roi, brain, orig_wm,
            attack_type, param, "direct", nc_threshold, ber_threshold_pct,
        ))
        if include_aligned:
            aligned_img = align_rotated_image(direct_img, angle=float(param))
            results.append(_evaluate_extraction_from_image(
                orig, aligned_img, roi, brain, orig_wm,
                attack_type, param, "aligned", nc_threshold, ber_threshold_pct,
            ))
    elif attack_type == "Image Cropping":
        direct_img = apply_cropping(wm_img, crop_percent=float(param), mode="resize")
        results.append(_evaluate_extraction_from_image(
            orig, direct_img, roi, brain, orig_wm,
            attack_type, param, "direct", nc_threshold, ber_threshold_pct,
        ))
        if include_aligned:
            aligned_img = align_cropped_image(wm_img, crop_percent=float(param))
            results.append(_evaluate_extraction_from_image(
                orig, aligned_img, roi, brain, orig_wm,
                attack_type, param, "aligned", nc_threshold, ber_threshold_pct,
            ))
    else:
        attacked_img = apply_attack(wm_img, attack_type, param, seed=seed)
        results.append(_evaluate_extraction_from_image(
            orig, attacked_img, roi, brain, orig_wm,
            attack_type, param, "direct", nc_threshold, ber_threshold_pct,
        ))

    return results


def evaluate_all_attacks_on_image(
    original_mri: np.ndarray,
    watermarked_mri: np.ndarray,
    roi_mask: np.ndarray,
    brain_mask: np.ndarray,
    original_watermark: np.ndarray,
    attack_params: Optional[Dict[str, List[Any]]] = None,
    include_baseline: bool = True,
    include_aligned: bool = True,
    seed: int = DEFAULT_SEED,
    nc_threshold: float = DEFAULT_NC_THRESHOLD,
    ber_threshold_pct: float = DEFAULT_BER_THRESHOLD_PCT,
) -> List[Dict[str, Any]]:
    """Run all configured attacks & severity levels independently on one watermarked MRI."""
    params_map = ATTACK_PARAMS if attack_params is None else attack_params
    all_results: List[Dict[str, Any]] = []

    if include_baseline:
        all_results.append(_evaluate_extraction_from_image(
            _prepare_uint8_gray(original_mri),
            _prepare_uint8_gray(watermarked_mri),
            np.asarray(roi_mask).copy(),
            np.asarray(brain_mask).copy(),
            _prepare_binary_watermark(original_watermark),
            attack_type="No Attack (Baseline)",
            param=0,
            alignment_mode="none",
            nc_threshold=nc_threshold,
            ber_threshold_pct=ber_threshold_pct,
        ))

    for attack_type, severities in params_map.items():
        for param in severities:
            all_results.extend(evaluate_single_attack(
                original_mri=original_mri,
                watermarked_mri=watermarked_mri,
                roi_mask=roi_mask,
                brain_mask=brain_mask,
                original_watermark=original_watermark,
                attack_type=attack_type,
                param=param,
                seed=seed,
                include_aligned=include_aligned,
                nc_threshold=nc_threshold,
                ber_threshold_pct=ber_threshold_pct,
            ))

    return all_results


def results_to_dataframe(results: List[Dict[str, Any]], drop_arrays: bool = True) -> pd.DataFrame:
    """Convert a list of evaluation result dicts into a clean DataFrame."""
    rows = []
    for rec in results:
        row = dict(rec)
        if drop_arrays:
            row.pop("attacked_image", None)
            row.pop("extracted_watermark", None)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_attack_results(
    detailed_df: pd.DataFrame,
    total_dataset_images: Optional[int] = None,
) -> pd.DataFrame:
    """Aggregate per-image attack results into an attack- and severity-wise summary table.

    Failed extractions and failed embeddings remain visible explicitly in counts
    and denominator columns — no silent row dropping.
    """
    if detailed_df.empty:
        return pd.DataFrame()

    # Keep only rows that have an attack_type defined
    group_cols = ["attack_type", "parameter", "parameter_label", "alignment_mode"]
    summary_rows: List[Dict[str, Any]] = []

    for keys, grp in detailed_df.groupby(group_cols, sort=False, dropna=False):
        attack_type, param, param_label, align_mode = keys
        n_rows = int(len(grp))

        if "embedding_status" in grp.columns:
            emb_ok_mask = grp["embedding_status"] == "OK"
            n_emb_ok = int(emb_ok_mask.sum())
            n_emb_fail = int((~emb_ok_mask).sum())
            eval_grp = grp[emb_ok_mask]
        else:
            n_emb_ok = n_rows
            n_emb_fail = 0
            eval_grp = grp

        n_ext_ok = int((eval_grp["extraction_status"] == "OK").sum()) if len(eval_grp) else 0
        n_ext_fail = int(n_emb_ok - n_ext_ok)

        ok_grp = eval_grp[eval_grp["extraction_status"] == "OK"]
        n_verified = int(ok_grp["verification_passed"].astype(bool).sum()) if len(ok_grp) else 0
        n_ver_failed = int(n_emb_ok - n_verified)
        n_exact = int(ok_grp["exact_recovery"].astype(bool).sum()) if len(ok_grp) else 0

        # Valid numeric values
        ssim_vals = pd.to_numeric(eval_grp["ssim_orig_vs_attacked"], errors="coerce").dropna()
        psnr_vals = pd.to_numeric(eval_grp["psnr_orig_vs_attacked_db"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        ber_vals = pd.to_numeric(ok_grp["ber_percent"], errors="coerce").dropna()
        nc_vals = pd.to_numeric(ok_grp["nc"], errors="coerce").dropna()
        acc_vals = pd.to_numeric(ok_grp["bit_accuracy_percent"], errors="coerce").dropna()

        denom_total = int(total_dataset_images) if total_dataset_images is not None else n_rows
        summary_rows.append({
            "attack_type": attack_type,
            "parameter": param,
            "parameter_label": param_label,
            "alignment_mode": align_mode,
            "total_dataset_images": denom_total,
            "embedding_succeeded": n_emb_ok,
            "embedding_failed": n_emb_fail,
            "evaluated_images": n_emb_ok,
            "successful_extractions": n_ext_ok,
            "failed_extractions": n_ext_fail,
            "verification_passed_count": n_verified,
            "verification_failed_count": n_ver_failed,
            "exact_recovery_count": n_exact,
            "extraction_success_rate_among_embedded_pct": (100.0 * n_ext_ok / n_emb_ok) if n_emb_ok else 0.0,
            "verification_success_rate_among_embedded_pct": (100.0 * n_verified / n_emb_ok) if n_emb_ok else 0.0,
            "verification_success_rate_overall_pct": (100.0 * n_verified / denom_total) if denom_total else 0.0,
            "exact_recovery_rate_among_embedded_pct": (100.0 * n_exact / n_emb_ok) if n_emb_ok else 0.0,
            "mean_ssim": float(ssim_vals.mean()) if len(ssim_vals) else np.nan,
            "std_ssim": float(ssim_vals.std(ddof=0)) if len(ssim_vals) else np.nan,
            "mean_psnr_db": float(psnr_vals.mean()) if len(psnr_vals) else np.nan,
            "mean_ber_percent": float(ber_vals.mean()) if len(ber_vals) else np.nan,
            "std_ber_percent": float(ber_vals.std(ddof=0)) if len(ber_vals) else np.nan,
            "min_ber_percent": float(ber_vals.min()) if len(ber_vals) else np.nan,
            "max_ber_percent": float(ber_vals.max()) if len(ber_vals) else np.nan,
            "mean_nc": float(nc_vals.mean()) if len(nc_vals) else np.nan,
            "std_nc": float(nc_vals.std(ddof=0)) if len(nc_vals) else np.nan,
            "min_nc": float(nc_vals.min()) if len(nc_vals) else np.nan,
            "max_nc": float(nc_vals.max()) if len(nc_vals) else np.nan,
            "mean_bit_accuracy_percent": float(acc_vals.mean()) if len(acc_vals) else np.nan,
        })

    return pd.DataFrame(summary_rows)
