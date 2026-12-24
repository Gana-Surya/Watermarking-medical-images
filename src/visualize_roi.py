
from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]

IMAGE_DIR = PROJECT_DIR / "data" / "processed_mri" / "Testing"
ROI_DIR = PROJECT_DIR / "outputs" / "roi_masks"

REVIEW_DIR = PROJECT_DIR / "outputs" / "roi_review"

REVIEW_DIR.mkdir(parents=True, exist_ok=True)


def find_image(stem):

    for path in IMAGE_DIR.rglob("*"):

        if path.is_file() and path.stem == stem:
            if path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                return path

    return None


def main():

    roi_files = sorted(ROI_DIR.glob("*_roi.png"))

    if not roi_files:
        print("No ROI masks found.")
        return

    print("\n========== ROI VISUALIZATION ==========")

    for roi_path in roi_files:

        stem = roi_path.stem.replace("_roi", "")

        image_path = find_image(stem)

        if image_path is None:
            print(f"Original image missing: {stem}")
            continue

        original = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        roi = cv2.imread(
            str(roi_path),
            cv2.IMREAD_GRAYSCALE
        )

        if original is None or roi is None:
            print(f"Could not read: {stem}")
            continue

        original = cv2.resize(original, (224, 224))
        roi = cv2.resize(roi, (224, 224))

        original_rgb = cv2.cvtColor(
            original,
            cv2.COLOR_GRAY2BGR
        )

        # Green indicates candidate embedding areas
        overlay = original_rgb.copy()

        green_region = roi > 0

        overlay[green_region] = (
            0.5 * overlay[green_region] +
            0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        # Side-by-side comparison
        combined = np.hstack([
            original_rgb,
            cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR),
            overlay
        ])

        output_path = REVIEW_DIR / f"{stem}_review.png"

        cv2.imwrite(
            str(output_path),
            combined
        )

        print(f"Saved: {output_path}")

    print("\nVisualization completed.")


if __name__ == "__main__":
    main()
