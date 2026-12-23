
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from skimage.metrics import structural_similarity


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation"


# ==========================================
# 2. EVALUATION FUNCTION
# ==========================================

def evaluate_watermark(
    original_mri,
    watermarked_mri,
    original_watermark,
    extracted_watermark,
    output_dir=None,
    save=True
):
    """
    Evaluate MRI image quality and watermark recovery.

    Parameters
    ----------
    original_mri : numpy.ndarray
        Original grayscale MRI.

    watermarked_mri : numpy.ndarray
        Watermarked grayscale MRI.

    original_watermark : numpy.ndarray
        Original binary watermark.

    extracted_watermark : numpy.ndarray
        Extracted binary watermark.

    output_dir : str or Path, optional
        Directory to save evaluation CSV.

    save : bool
        Whether to save evaluation results.

    Returns
    -------
    dict
        Complete evaluation metrics.
    """

    print("\n========== WATERMARK EVALUATION ==========")

    # --------------------------------------
    # INPUT VALIDATION
    # --------------------------------------

    arrays = [
        original_mri,
        watermarked_mri,
        original_watermark,
        extracted_watermark
    ]

    if any(array is None for array in arrays):
        raise ValueError(
            "All four input arrays are required."
        )

    original = np.asarray(original_mri)
    watermarked = np.asarray(watermarked_mri)

    original_wm = np.asarray(original_watermark)
    extracted_wm = np.asarray(extracted_watermark)

    if original.ndim != 2 or watermarked.ndim != 2:
        raise ValueError("MRI images must be grayscale 2D arrays.")

    if original.shape != watermarked.shape:
        raise ValueError("MRI dimensions do not match.")

    if original_wm.shape != extracted_wm.shape:
        raise ValueError("Watermark dimensions do not match.")

    if original_wm.size == 0:
        raise ValueError("Watermarks cannot be empty.")

    if not np.isfinite(original).all() or not np.isfinite(watermarked).all():
        raise ValueError("MRI images contain invalid values.")

    if not np.isfinite(original_wm).all() or not np.isfinite(extracted_wm).all():
        raise ValueError("Watermarks contain invalid values.")

    # --------------------------------------
    # NORMALIZE MRI
    # --------------------------------------

    original = np.clip(
        original, 0, 255
    ).astype(np.uint8)

    watermarked = np.clip(
        watermarked, 0, 255
    ).astype(np.uint8)

    # --------------------------------------
    # NORMALIZE WATERMARKS
    # --------------------------------------

    original_wm = (
        original_wm > 0
    ).astype(np.uint8)

    extracted_wm = (
        extracted_wm > 0
    ).astype(np.uint8)

    # ======================================
    # 1. MSE
    # ======================================

    difference = (
        original.astype(np.float64)
        - watermarked.astype(np.float64)
    )

    mse = float(
        np.mean(difference ** 2)
    )

    # ======================================
    # 2. PSNR
    # ======================================

    if mse == 0:

        psnr = float("inf")

    else:

        psnr = float(
            10 * np.log10((255 ** 2) / mse)
        )

    # ======================================
    # 3. SSIM
    # ======================================

    ssim = float(
        structural_similarity(
            original,
            watermarked,
            data_range=255
        )
    )

    # ======================================
    # 4. NORMALIZED CORRELATION
    # ======================================

    w1 = original_wm.astype(np.float64).flatten()

    w2 = extracted_wm.astype(np.float64).flatten()

    denominator = np.sqrt(
        np.sum(w1 ** 2) *
        np.sum(w2 ** 2)
    )

    if denominator == 0:

        nc = (
            1.0
            if np.array_equal(w1, w2)
            else 0.0
        )

    else:

        nc = float(
            np.sum(w1 * w2) / denominator
        )

    # ======================================
    # 5. BIT ACCURACY
    # ======================================

    matching_bits = int(
        np.sum(original_wm == extracted_wm)
    )

    total_bits = int(original_wm.size)

    incorrect_bits = (
        total_bits - matching_bits
    )

    bit_accuracy = (
        matching_bits / total_bits
    ) * 100

    bit_error_rate = (
        incorrect_bits / total_bits
    ) * 100

    # ======================================
    # 6. ROI-INDEPENDENT IMAGE METRICS
    # ======================================

    # These metrics evaluate the complete MRI,
    # including the protected ROI.

    # ======================================
    # 7. COLLECT RESULTS
    # ======================================

    results = {

        "MSE": mse,

        "PSNR_dB": psnr,

        "SSIM": ssim,

        "NC": float(nc),

        "Total_Bits": total_bits,

        "Matching_Bits": matching_bits,

        "Incorrect_Bits": incorrect_bits,

        "Bit_Accuracy_Percent": float(bit_accuracy),

        "Bit_Error_Rate_Percent": float(bit_error_rate),

        "Perfect_Recovery": bool(
            matching_bits == total_bits
        )
    }

    # ======================================
    # 8. DISPLAY RESULTS
    # ======================================

    print("\n========== IMAGE QUALITY ==========")

    print(f"MSE  : {mse:.6f}")
    print(f"PSNR : {psnr:.4f} dB")
    print(f"SSIM : {ssim:.6f}")

    print("\n========== WATERMARK QUALITY ==========")

    print(f"NC              : {nc:.6f}")
    print(f"Total bits      : {total_bits}")
    print(f"Matching bits   : {matching_bits}")
    print(f"Incorrect bits  : {incorrect_bits}")
    print(f"Bit accuracy    : {bit_accuracy:.4f}%")
    print(f"Bit error rate  : {bit_error_rate:.4f}%")

    # ======================================
    # 9. SAVE RESULTS
    # ======================================

    csv_path = None

    if save:

        if output_dir is None:
            output_dir = OUTPUT_DIR

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        df = pd.DataFrame([results])

        csv_path = output_dir / "evaluation_results.csv"

        df.to_csv(
            csv_path,
            index=False
        )

        print("\nSaved:", csv_path)

    results["csv_path"] = (
        str(csv_path) if csv_path else None
    )

    print("\nEvaluation completed successfully!")

    return results


# ==========================================
# 10. STANDALONE EXECUTION
# ==========================================

def main():

    original_path = (
        BASE_DIR / "data" / "processed_mri" /
        "Testing" / "glioma" / "Te-gl_0067.png"
    )

    watermarked_path = (
        BASE_DIR / "outputs" / "watermarked" /
        "Te-gl_0067_watermarked.png"
    )

    original_wm_path = (
        BASE_DIR / "outputs" / "watermark" /
        "binary_watermark.npy"
    )

    extracted_wm_path = (
        BASE_DIR / "outputs" / "extracted" /
        "extracted_watermark.npy"
    )

    original = cv2.imread(
        str(original_path),
        cv2.IMREAD_GRAYSCALE
    )

    watermarked = cv2.imread(
        str(watermarked_path),
        cv2.IMREAD_GRAYSCALE
    )

    if original is None:
        raise FileNotFoundError(original_path)

    if watermarked is None:
        raise FileNotFoundError(watermarked_path)

    original_wm = np.load(original_wm_path)

    extracted_wm = np.load(extracted_wm_path)

    results = evaluate_watermark(
        original_mri=original,
        watermarked_mri=watermarked,
        original_watermark=original_wm,
        extracted_watermark=extracted_wm
    )

    print("\nFinal evaluation:", results)


if __name__ == "__main__":
    main()
