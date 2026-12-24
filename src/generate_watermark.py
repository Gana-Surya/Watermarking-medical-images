
from pathlib import Path
import numpy as np
from PIL import Image


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_DIR / "outputs" / "watermark"

SIZE = 32
RANDOM_SEED = 42


# ==========================================
# 2. WATERMARK GENERATION
# ==========================================

def generate_watermark(
    output_dir=None,
    save=True
):
    """
    Generate a reproducible binary watermark.

    Parameters
    ----------
    output_dir : str or Path, optional
        Directory where watermark files will be saved.

    save : bool
        Whether to save the watermark as NPY and PNG.

    Returns
    -------
    dict
        Contains binary watermark, visual image and statistics.
    """

    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir = Path(output_dir)

    # Generate reproducible binary watermark
    rng = np.random.default_rng(RANDOM_SEED)

    watermark = rng.integers(
        0,
        2,
        size=(SIZE, SIZE),
        dtype=np.uint8
    )

    # Create visual representation
    watermark_image = Image.fromarray(
        watermark * 255
    )

    npy_path = None
    png_path = None

    # --------------------------------------
    # SAVE WATERMARK
    # --------------------------------------

    if save:

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        npy_path = output_dir / "binary_watermark.npy"

        png_path = output_dir / "binary_watermark.png"

        np.save(
            npy_path,
            watermark
        )

        watermark_image.save(
            png_path
        )

    # --------------------------------------
    # STATISTICS
    # --------------------------------------

    results = {

        "watermark": watermark,

        "watermark_image": watermark_image,

        "size": watermark.shape,

        "total_bits": int(watermark.size),

        "zero_bits": int(np.sum(watermark == 0)),

        "one_bits": int(np.sum(watermark == 1)),

        "npy_path": str(npy_path) if npy_path else None,

        "png_path": str(png_path) if png_path else None
    }

    print("\n========== WATERMARK GENERATION ==========")

    print("Watermark size:", watermark.shape)

    print("Total bits:", watermark.size)

    print("Zero bits:", results["zero_bits"])

    print("One bits:", results["one_bits"])

    print("Saved:", output_dir if save else "Not saved")

    print("Watermark generated successfully!")

    return results


# ==========================================
# 3. STANDALONE EXECUTION
# ==========================================

def main():

    results = generate_watermark()

    print("\nGenerated watermark:", results["size"])


if __name__ == "__main__":
    main()
