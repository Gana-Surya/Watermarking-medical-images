
import numpy as np

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_WATERMARK_PATH = (
    BASE_DIR / "outputs" / "watermark" /
    "binary_watermark.npy"
)

EXTRACTED_WATERMARK_PATH = (
    BASE_DIR / "outputs" / "extracted" /
    "extracted_watermark.npy"
)


# ==========================================
# 2. WATERMARK VERIFICATION
# ==========================================

def verify_watermark(
    original=None,
    extracted=None
):
    """
    Compare original and extracted watermarks.

    Parameters
    ----------
    original : numpy.ndarray, optional
        Original binary watermark.

    extracted : numpy.ndarray, optional
        Extracted binary watermark.

    If arrays are not supplied, the function
    loads them from the default project paths.

    Returns
    -------
    dict
        Verification statistics and NC.
    """

    print("\n========== WATERMARK VERIFICATION ==========")

    # --------------------------------------
    # LOAD WATERMARKS IF REQUIRED
    # --------------------------------------

    if original is None:
        if not ORIGINAL_WATERMARK_PATH.exists():
            raise FileNotFoundError(ORIGINAL_WATERMARK_PATH)

        original = np.load(ORIGINAL_WATERMARK_PATH)

    if extracted is None:
        if not EXTRACTED_WATERMARK_PATH.exists():
            raise FileNotFoundError(EXTRACTED_WATERMARK_PATH)

        extracted = np.load(EXTRACTED_WATERMARK_PATH)

    original = np.asarray(original)
    extracted = np.asarray(extracted)

    print("Original shape:", original.shape)
    print("Extracted shape:", extracted.shape)

    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    if original.shape != extracted.shape:
        raise ValueError(
            "Watermark dimensions do not match!"
        )

    if original.size == 0:
        raise ValueError("Watermarks cannot be empty.")

    if not np.isin(original, [0, 1, 0.0, 255]).all():
        raise ValueError("Original watermark contains invalid values.")

    if not np.isin(extracted, [0, 1, 0.0, 255]).all():
        raise ValueError("Extracted watermark contains invalid values.")

    # --------------------------------------
    # BINARY NORMALIZATION
    # --------------------------------------

    original = (original > 0).astype(np.uint8)

    extracted = (extracted > 0).astype(np.uint8)

    # --------------------------------------
    # BIT ACCURACY
    # --------------------------------------

    total_bits = int(original.size)

    matching_bits = int(
        np.sum(original == extracted)
    )

    incorrect_bits = total_bits - matching_bits

    bit_accuracy = (
        matching_bits / total_bits
    ) * 100

    bit_error_rate = (
        incorrect_bits / total_bits
    ) * 100

    # --------------------------------------
    # NORMALIZED CORRELATION
    # --------------------------------------

    original_float = original.astype(np.float64)

    extracted_float = extracted.astype(np.float64)

    numerator = np.sum(
        original_float * extracted_float
    )

    denominator = np.sqrt(
        np.sum(original_float ** 2) *
        np.sum(extracted_float ** 2)
    )

    if denominator == 0:

        # Both watermarks contain only zeros.
        if np.array_equal(original, extracted):
            nc = 1.0
        else:
            nc = 0.0

    else:

        nc = float(numerator / denominator)

    # --------------------------------------
    # RESULTS
    # --------------------------------------

    results = {

        "total_bits": total_bits,

        "matching_bits": matching_bits,

        "incorrect_bits": incorrect_bits,

        "bit_accuracy": float(bit_accuracy),

        "bit_error_rate": float(bit_error_rate),

        "nc": float(nc),

        "perfect_recovery": bool(
            matching_bits == total_bits
        ),

        "original_watermark": original,

        "extracted_watermark": extracted
    }

    # --------------------------------------
    # PRINT RESULTS
    # --------------------------------------

    print("\nTotal bits:", total_bits)

    print("Matching bits:", matching_bits)

    print("Incorrect bits:", incorrect_bits)

    print(f"Bit accuracy: {bit_accuracy:.2f}%")

    print(f"Bit error rate: {bit_error_rate:.2f}%")

    print(f"Normalized Correlation: {nc:.6f}")

    if matching_bits == total_bits:

        print("\nSUCCESS: Perfect watermark recovery!")

    else:

        print("\nWARNING: Watermark recovery contains errors.")

    print("============================================")

    return results


# ==========================================
# 3. MAIN
# ==========================================

if __name__ == "__main__":

    results = verify_watermark()

    print("\nFinal verification results:")

    print("Accuracy:", results["bit_accuracy"])

    print("NC:", results["nc"])
