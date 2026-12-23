
from pathlib import Path
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed_mri" / "Testing"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "brain_masks"

REVIEW_DIR = PROJECT_DIR / "outputs" / "brain_mask_review"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_SIZE = 224


# ==========================================
# 2. LOAD MRI IMAGE
# ==========================================

def load_mri(image_input):

    """
    Load an MRI from a file path or NumPy array.

    Returns a 224 x 224 grayscale image.
    """

    if isinstance(image_input, (str, Path)):

        image = cv2.imread(
            str(image_input),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Cannot read image: {image_input}"
            )

    else:

        image = np.asarray(image_input)

        if image.ndim == 3:

            image = cv2.cvtColor(
                image.astype(np.uint8),
                cv2.COLOR_RGB2GRAY
            )

        if image.ndim != 2:
            raise ValueError(
                "MRI must be a grayscale or RGB image."
            )

        if not np.isfinite(image).all():
            raise ValueError("MRI contains invalid values.")

        image = np.clip(
            image, 0, 255
        ).astype(np.uint8)

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return image


# ==========================================
# 3. GENERATE APPROXIMATE HEAD MASK
# ==========================================

def generate_brain_mask(image):

    """
    Generate an approximate foreground mask.

    NOTE:
    This is a classical image-processing mask,
    not a clinically validated brain segmentation.
    """

    if image is None:
        raise ValueError("Input MRI is empty.")

    if image.ndim != 2:
        raise ValueError("Expected grayscale MRI.")

    # Smooth image to reduce noise
    blurred = cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )

    # Otsu thresholding
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphological closing
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Find external contours
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:

        return np.zeros_like(
            image,
            dtype=np.uint8
        )

    # Select largest connected foreground component
    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    mask = np.zeros_like(
        image,
        dtype=np.uint8
    )

    cv2.drawContours(
        mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    # Smooth resulting boundary
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return mask


# ==========================================
# 4. CREATE VISUALIZATION
# ==========================================

def create_overlay(image, mask):

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2RGB
    )

    overlay = image_rgb.copy()

    overlay[mask > 0] = (
        0.5 * image_rgb[mask > 0] +
        0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)

    return overlay


# ==========================================
# 5. SAVE VISUAL REVIEW
# ==========================================

def save_review(
    image,
    mask,
    image_name="uploaded_mri",
    output_dir=None
):

    if output_dir is None:
        output_dir = REVIEW_DIR

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    overlay = create_overlay(
        image,
        mask
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4)
    )

    axes[0].imshow(
        image,
        cmap="gray"
    )

    axes[0].set_title("Original MRI")

    axes[1].imshow(
        mask,
        cmap="gray"
    )

    axes[1].set_title("Approximate Foreground Mask")

    axes[2].imshow(overlay)

    axes[2].set_title("Foreground Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output_path = output_dir / (
        Path(image_name).stem + "_brain_review.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_path


# ==========================================
# 6. PROCESS SINGLE MRI
# ==========================================

def process_brain_mask(
    image_input,
    image_name="uploaded_mri",
    save=True
):

    """
    Process one uploaded MRI.

    This function is intended for Streamlit integration.

    Returns:
        original MRI
        brain mask
        overlay
        mask area
        output paths
    """

    print("\n========== SINGLE MRI BRAIN MASK ==========")

    # Load and resize MRI
    image = load_mri(image_input)

    # Generate mask
    mask = generate_brain_mask(image)

    # Calculate foreground area
    area = (
        np.count_nonzero(mask) /
        mask.size
    ) * 100

    print("MRI dimensions:", image.shape)

    print(f"Foreground area: {area:.2f}%")

    # Validate mask
    if area < 2 or area > 95:

        raise RuntimeError(
            f"Invalid foreground mask area: {area:.2f}%"
        )

    # Generate visualization
    overlay = create_overlay(
        image,
        mask
    )

    mask_path = None
    review_path = None

    # --------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------

    if save:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        mask_path = OUTPUT_DIR / (
            Path(image_name).stem + ".png"
        )

        success = cv2.imwrite(
            str(mask_path),
            mask
        )

        if not success:
            raise IOError("Could not save brain mask.")

        review_path = save_review(
            image,
            mask,
            image_name
        )

    # --------------------------------------
    # RETURN RESULTS
    # --------------------------------------

    results = {

        "image": image,

        "brain_mask": mask,

        "overlay": overlay,

        "mask_area": float(area),

        "mask_path": str(mask_path) if mask_path else None,

        "review_path": str(review_path) if review_path else None
    }

    print("Brain mask generated successfully!")

    return results


# ==========================================
# 7. PROCESS COMPLETE DATASET
# ==========================================

def main():

    print("\n========== BRAIN MASK GENERATION ==========")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    successful = 0
    skipped = 0

    for class_name in CLASSES:

        class_folder = DATA_DIR / class_name

        if not class_folder.exists():

            print(f"Missing folder: {class_folder}")

            continue

        images = sorted(
            class_folder.glob("*.png")
        )

        print(f"\nClass: {class_name}")

        for image_path in images:

            try:

                results = process_brain_mask(
                    image_input=image_path,
                    image_name=image_path.name,
                    save=True
                )

                print(
                    f"{image_path.name} "
                    f"| Foreground area: "
                    f"{results['mask_area']:.2f}%"
                )

                successful += 1

            except Exception as error:

                print(
                    f"Error processing "
                    f"{image_path.name}: {error}"
                )

                skipped += 1

    print("\n========== SUMMARY ==========")

    print("Successfully generated:", successful)

    print("Skipped:", skipped)

    print("Masks saved to:", OUTPUT_DIR)

    print("Review images saved to:", REVIEW_DIR)


if __name__ == "__main__":
    main()
