
import cv2
import numpy as np
import pywt

from pathlib import Path
from scipy.fft import dctn, idctn


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

BLOCK_SIZE = 4
EMBED_STRENGTH = 12.0
BRAIN_THRESHOLD = 0.80

# Three bits per eligible block
COEFFICIENTS = [
    (0, 1),
    (1, 0),
    (1, 1)
]


# ==========================================
# 2. QIM EMBEDDING
# ==========================================

def embed_bit(coefficient, bit):

    q = int(np.round(
        coefficient / EMBED_STRENGTH
    ))

    if q % 2 != int(bit):

        lower = q - 1
        upper = q + 1

        if abs(
            coefficient - lower * EMBED_STRENGTH
        ) <= abs(
            coefficient - upper * EMBED_STRENGTH
        ):
            q = lower
        else:
            q = upper

    return q * EMBED_STRENGTH


# ==========================================
# 3. CAPACITY ANALYSIS
# ==========================================

def check_capacity(roi, brain, total_bits):

    height, width = roi.shape

    eligible = 0

    for y in range(0, height, BLOCK_SIZE):

        for x in range(0, width, BLOCK_SIZE):

            roi_block = roi[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE
            ]

            brain_block = brain[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE
            ]

            # Protect ROI blocks
            if np.any(roi_block):
                continue

            coverage = np.mean(brain_block)

            if coverage >= BRAIN_THRESHOLD:
                eligible += 1

    capacity = eligible * len(COEFFICIENTS)

    required = int(np.ceil(
        total_bits / len(COEFFICIENTS)
    ))

    print("\n========== CAPACITY ANALYSIS ==========")

    print("Eligible blocks:", eligible)
    print("Bits per block:", len(COEFFICIENTS))
    print("Available capacity:", capacity)
    print("Required bits:", total_bits)
    print("Required blocks:", required)

    print("=======================================")

    if capacity < total_bits:

        raise RuntimeError(
            f"Insufficient embedding capacity. "
            f"Available: {capacity}, Required: {total_bits}"
        )

    return eligible


# ==========================================
# 4. MAIN REUSABLE EMBEDDING FUNCTION
# ==========================================

def embed_watermark(
    mri,
    roi,
    brain,
    watermark,
    output_path=None
):
    """
    Embed a binary watermark into an MRI image.

    Parameters
    ----------
    mri : numpy.ndarray
        Original grayscale MRI image.

    roi : numpy.ndarray
        ROI mask. ROI blocks are protected.

    brain : numpy.ndarray
        Brain mask.

    watermark : numpy.ndarray
        Binary watermark, expected to be 32x32.

    output_path : str or Path, optional
        Location to save the watermarked MRI.

    Returns
    -------
    dict
        Watermarked image and evaluation information.
    """

    print("\n========== DWT-DCT WATERMARK EMBEDDING ==========")

    # --------------------------------------
    # INPUT VALIDATION
    # --------------------------------------

    if mri is None or roi is None or brain is None:
        raise ValueError("MRI and both masks are required.")

    if watermark is None:
        raise ValueError("Watermark is required.")

    mri = np.asarray(mri)
    roi = np.asarray(roi)
    brain = np.asarray(brain)
    watermark = np.asarray(watermark)

    if mri.ndim != 2:
        raise ValueError("MRI must be a grayscale 2D image.")

    if roi.ndim != 2 or brain.ndim != 2:
        raise ValueError("ROI and brain masks must be 2D.")

    if mri.shape != roi.shape or mri.shape != brain.shape:
        raise ValueError(
            "MRI, ROI and brain mask dimensions do not match."
        )

    if watermark.shape != (32, 32):
        raise ValueError(
            f"Expected a 32x32 watermark, got {watermark.shape}."
        )

    if not np.isin(watermark, [0, 1]).all():
        raise ValueError(
            "Watermark must contain binary values (0 and 1)."
        )

    if (
        mri.shape[0] % BLOCK_SIZE != 0
        or mri.shape[1] % BLOCK_SIZE != 0
    ):
        raise ValueError(
            "MRI dimensions must be divisible by block size."
        )

    # --------------------------------------
    # PREPARE INPUTS
    # --------------------------------------

    mri = np.clip(mri, 0, 255).astype(np.uint8)

    roi = (roi > 0).astype(np.uint8)
    brain = (brain > 0).astype(np.uint8)

    watermark_bits = watermark.flatten()

    total_bits = len(watermark_bits)

    height, width = mri.shape

    # --------------------------------------
    # CAPACITY CHECK
    # --------------------------------------

    eligible_blocks = check_capacity(
        roi,
        brain,
        total_bits
    )

    # --------------------------------------
    # INITIALIZE
    # --------------------------------------

    watermarked = mri.astype(
        np.float32
    ).copy()

    embedded_bits = 0
    used_blocks = 0

    # --------------------------------------
    # BLOCK-WISE DWT-DCT EMBEDDING
    # --------------------------------------

    for y in range(0, height, BLOCK_SIZE):

        for x in range(0, width, BLOCK_SIZE):

            if embedded_bits >= total_bits:
                break

            y2 = y + BLOCK_SIZE
            x2 = x + BLOCK_SIZE

            roi_block = roi[y:y2, x:x2]
            brain_block = brain[y:y2, x:x2]

            # Protect ROI blocks
            if np.any(roi_block):
                continue

            # Brain coverage requirement
            brain_coverage = np.mean(brain_block)

            if brain_coverage < BRAIN_THRESHOLD:
                continue

            used_blocks += 1

            block = watermarked[y:y2, x:x2]

            # Haar DWT
            LL, (LH, HL, HH) = pywt.dwt2(
                block,
                "haar"
            )

            # DCT
            transformed = dctn(
                LL,
                norm="ortho"
            )

            # Embed three bits
            for cy, cx in COEFFICIENTS:

                if embedded_bits >= total_bits:
                    break

                bit = watermark_bits[embedded_bits]

                transformed[cy, cx] = embed_bit(
                    transformed[cy, cx],
                    bit
                )

                embedded_bits += 1

            # Inverse DCT
            modified_LL = idctn(
                transformed,
                norm="ortho"
            )

            # Inverse DWT
            reconstructed = pywt.idwt2(
                (
                    modified_LL,
                    (LH, HL, HH)
                ),
                "haar"
            )

            watermarked[y:y2, x:x2] = (
                reconstructed[:BLOCK_SIZE, :BLOCK_SIZE]
            )

        if embedded_bits >= total_bits:
            break

    # --------------------------------------
    # EMBEDDING VALIDATION
    # --------------------------------------

    if embedded_bits != total_bits:

        raise RuntimeError(
            f"Incomplete embedding: "
            f"{embedded_bits}/{total_bits}"
        )

    # --------------------------------------
    # CONVERT TO UINT8
    # --------------------------------------

    watermarked_uint8 = np.clip(
        np.round(watermarked),
        0,
        255
    ).astype(np.uint8)

    # --------------------------------------
    # SAVE OUTPUT (OPTIONAL)
    # --------------------------------------

    saved_path = None

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        success = cv2.imwrite(
            str(output_path),
            watermarked_uint8
        )

        if not success:
            raise IOError(
                f"Could not save watermarked MRI: {output_path}"
            )

        saved_path = str(output_path)

    # --------------------------------------
    # IMAGE QUALITY
    # --------------------------------------

    difference = (
        mri.astype(np.float64)
        - watermarked_uint8.astype(np.float64)
    )

    mse = float(np.mean(difference ** 2))

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = float(
            10 * np.log10((255 ** 2) / mse)
        )

    # --------------------------------------
    # ROI PRESERVATION
    # --------------------------------------

    original_roi = mri[roi == 1]

    watermarked_roi = watermarked_uint8[roi == 1]

    roi_unchanged = bool(
        np.array_equal(original_roi, watermarked_roi)
    )

    # --------------------------------------
    # RESULTS
    # --------------------------------------

    results = {

        "watermarked_image": watermarked_uint8,

        "psnr": psnr,

        "mse": mse,

        "embedded_bits": embedded_bits,

        "total_bits": total_bits,

        "blocks_used": used_blocks,

        "eligible_blocks": eligible_blocks,

        "capacity": eligible_blocks * len(COEFFICIENTS),

        "roi_unchanged": roi_unchanged,

        "output_path": saved_path
    }

    print("\n========== EMBEDDING RESULTS ==========")

    print("Embedded bits:", embedded_bits)
    print("Blocks used:", used_blocks)
    print("PSNR:", psnr)
    print("MSE:", mse)
    print("ROI unchanged:", roi_unchanged)
    print("Saved path:", saved_path)

    print("\nWatermark embedding completed successfully!")

    return results


# ==========================================
# 5. STANDALONE TESTING (OPTIONAL)
# ==========================================

def main():

    MRI_PATH = (
        BASE_DIR / "data" / "processed_mri" /
        "Testing" / "glioma" / "Te-gl_0067.png"
    )

    ROI_PATH = (
        BASE_DIR / "outputs" / "roi_masks" /
        "Te-gl_0067_roi.npy"
    )

    BRAIN_PATH = (
        BASE_DIR / "outputs" / "brain_masks" /
        "Te-gl_0067.png"
    )

    WATERMARK_PATH = (
        BASE_DIR / "outputs" / "watermark" /
        "binary_watermark.npy"
    )

    OUTPUT_PATH = (
        BASE_DIR / "outputs" / "watermarked" /
        "Te-gl_0067_watermarked.png"
    )

    mri = cv2.imread(
        str(MRI_PATH),
        cv2.IMREAD_GRAYSCALE
    )

    brain = cv2.imread(
        str(BRAIN_PATH),
        cv2.IMREAD_GRAYSCALE
    )

    roi = np.load(ROI_PATH)
    watermark = np.load(WATERMARK_PATH)

    if mri is None or brain is None:
        raise FileNotFoundError(
            "Could not load MRI or brain mask."
        )

    results = embed_watermark(
        mri=mri,
        roi=roi,
        brain=brain,
        watermark=watermark,
        output_path=OUTPUT_PATH
    )

    print("\nFinal PSNR:", results["psnr"])


if __name__ == "__main__":
    main()
