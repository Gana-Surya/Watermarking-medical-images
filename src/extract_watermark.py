
import cv2
import numpy as np
import pywt

from pathlib import Path
from scipy.fft import dctn


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

BLOCK_SIZE = 4
EMBED_STRENGTH = 12.0
BRAIN_THRESHOLD = 0.80

COEFFICIENTS = [
    (0, 1),
    (1, 0),
    (1, 1)
]

WATERMARK_SIZE = (32, 32)
TOTAL_BITS = WATERMARK_SIZE[0] * WATERMARK_SIZE[1]


# ==========================================
# 2. EXTRACT WATERMARK
# ==========================================

def extract_watermark(
    watermarked_mri,
    roi_mask,
    brain_mask,
    output_dir=None,
    save=True
):
    """
    Extract a binary watermark from a watermarked MRI.

    Parameters
    ----------
    watermarked_mri : numpy.ndarray
        Watermarked grayscale MRI.

    roi_mask : numpy.ndarray
        ROI mask used during embedding.

    brain_mask : numpy.ndarray
        Brain mask used during embedding.

    output_dir : str or Path, optional
        Directory for extracted watermark files.

    save : bool
        Whether to save extracted NPY and PNG files.

    Returns
    -------
    dict
        Extracted watermark and extraction statistics.
    """

    print("\n========== DWT-DCT WATERMARK EXTRACTION ==========")

    # --------------------------------------
    # INPUT VALIDATION
    # --------------------------------------

    if (
        watermarked_mri is None
        or roi_mask is None
        or brain_mask is None
    ):
        raise ValueError(
            "Watermarked MRI, ROI mask and brain mask are required."
        )

    watermarked_mri = np.asarray(watermarked_mri)
    roi_mask = np.asarray(roi_mask)
    brain_mask = np.asarray(brain_mask)

    if watermarked_mri.ndim != 2:
        raise ValueError("Watermarked MRI must be grayscale.")

    if roi_mask.ndim != 2 or brain_mask.ndim != 2:
        raise ValueError("Both masks must be 2D arrays.")

    if watermarked_mri.shape != roi_mask.shape:
        raise ValueError(
            "MRI and ROI mask dimensions do not match."
        )

    if watermarked_mri.shape != brain_mask.shape:
        raise ValueError(
            "MRI and brain mask dimensions do not match."
        )

    height, width = watermarked_mri.shape

    if height % BLOCK_SIZE != 0 or width % BLOCK_SIZE != 0:
        raise ValueError(
            "MRI dimensions must be divisible by block size."
        )

    # --------------------------------------
    # NORMALIZE MASKS
    # --------------------------------------

    roi_mask = (roi_mask > 0).astype(np.uint8)

    # IMPORTANT:
    # This matches the binary normalization
    # used in embed_watermark.py.
    brain_mask = (brain_mask > 0).astype(np.uint8)

    extracted_bits = []

    eligible_blocks = 0

    # --------------------------------------
    # BLOCK-WISE EXTRACTION
    # --------------------------------------

    for y in range(0, height, BLOCK_SIZE):

        for x in range(0, width, BLOCK_SIZE):

            if len(extracted_bits) >= TOTAL_BITS:
                break

            block = watermarked_mri[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE
            ]

            roi_block = roi_mask[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE
            ]

            brain_block = brain_mask[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE
            ]

            # Protect ROI blocks
            if np.any(roi_block):
                continue

            # Same brain threshold as embedding
            brain_coverage = np.mean(brain_block)

            if brain_coverage < BRAIN_THRESHOLD:
                continue

            eligible_blocks += 1

            # ----------------------------------
            # HAAR DWT
            # ----------------------------------

            LL, (LH, HL, HH) = pywt.dwt2(
                block.astype(np.float32),
                "haar"
            )

            # ----------------------------------
            # DCT
            # ----------------------------------

            dct_block = dctn(
                LL,
                norm="ortho"
            )

            # ----------------------------------
            # EXTRACT EMBEDDED BITS
            # ----------------------------------

            for u, v in COEFFICIENTS:

                if len(extracted_bits) >= TOTAL_BITS:
                    break

                coefficient = dct_block[u, v]

                quantized_value = int(
                    np.round(
                        coefficient / EMBED_STRENGTH
                    )
                )

                bit = quantized_value % 2

                extracted_bits.append(bit)

        if len(extracted_bits) >= TOTAL_BITS:
            break

    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    print("\n========== EXTRACTION VALIDATION ==========")

    print("Eligible blocks:", eligible_blocks)

    print("Extracted bits:", len(extracted_bits))

    print("Required bits:", TOTAL_BITS)

    if len(extracted_bits) != TOTAL_BITS:

        raise RuntimeError(
            f"Insufficient extracted bits! "
            f"Expected {TOTAL_BITS}, "
            f"got {len(extracted_bits)}."
        )

    # --------------------------------------
    # RECONSTRUCT WATERMARK
    # --------------------------------------

    extracted_watermark = np.array(
        extracted_bits,
        dtype=np.uint8
    ).reshape(WATERMARK_SIZE)

    watermark_image = extracted_watermark * 255

    # --------------------------------------
    # SAVE OUTPUTS (OPTIONAL)
    # --------------------------------------

    npy_path = None
    png_path = None

    if save:

        if output_dir is None:
            output_dir = BASE_DIR / "outputs" / "extracted"

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        npy_path = output_dir / "extracted_watermark.npy"

        png_path = output_dir / "extracted_watermark.png"

        np.save(
            npy_path,
            extracted_watermark
        )

        success = cv2.imwrite(
            str(png_path),
            watermark_image
        )

        if not success:
            raise IOError(
                f"Could not save extracted watermark: {png_path}"
            )

    # --------------------------------------
    # FINAL RESULTS
    # --------------------------------------

    results = {

        "extracted_watermark": extracted_watermark,

        "watermark_image": watermark_image,

        "extracted_bits": len(extracted_bits),

        "eligible_blocks": eligible_blocks,

        "total_bits": TOTAL_BITS,

        "npy_path": str(npy_path) if npy_path else None,

        "png_path": str(png_path) if png_path else None
    }

    print("\n========== FINAL RESULTS ==========")

    print("Extracted watermark shape:", extracted_watermark.shape)

    print("Total extracted bits:", len(extracted_bits))

    print("Saved NPY:", npy_path)

    print("Saved PNG:", png_path)

    print("\nWatermark extraction completed successfully!")

    return results


# ==========================================
# 3. STANDALONE EXECUTION
# ==========================================

def main():

    watermarked_path = (
        BASE_DIR / "outputs" / "watermarked" /
        "Te-gl_0067_watermarked.png"
    )

    roi_path = (
        BASE_DIR / "outputs" / "roi_masks" /
        "Te-gl_0067_roi.npy"
    )

    brain_path = (
        BASE_DIR / "outputs" / "brain_masks" /
        "Te-gl_0067.png"
    )

    watermarked = cv2.imread(
        str(watermarked_path),
        cv2.IMREAD_GRAYSCALE
    )

    brain = cv2.imread(
        str(brain_path),
        cv2.IMREAD_GRAYSCALE
    )

    if watermarked is None:
        raise FileNotFoundError(watermarked_path)

    if brain is None:
        raise FileNotFoundError(brain_path)

    roi = np.load(roi_path)

    results = extract_watermark(
        watermarked_mri=watermarked,
        roi_mask=roi,
        brain_mask=brain
    )

    print(
        "\nExtracted watermark:",
        results["extracted_watermark"].shape
    )


if __name__ == "__main__":
    main()
