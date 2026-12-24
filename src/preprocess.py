
from pathlib import Path
from PIL import Image, ImageOps
from collections import Counter

# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_DIR / "data" / "brain_mri"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed_mri"

# Image configuration
IMAGE_SIZE = (224, 224)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

SPLITS = ["Training", "Testing"]

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}


def preprocess_image(input_path, output_path):

    try:
        with Image.open(input_path) as img:

            # Convert every image to grayscale
            img = img.convert("L")

            # Resize while preserving aspect ratio.
            # Remaining space is filled with black pixels.
            img = ImageOps.pad(
                img,
                IMAGE_SIZE,
                method=Image.Resampling.LANCZOS,
                color=0,
                centering=(0.5, 0.5)
            )

            # Save as PNG
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            img.save(output_path, format="PNG")

            return True

    except Exception as e:

        print(f"Error processing {input_path}: {e}")
        return False


def preprocess_dataset():

    print("\n========== MRI PREPROCESSING ==========")

    total_processed = 0
    total_failed = 0

    for split in SPLITS:

        print(f"\nProcessing {split} dataset...")

        for class_name in CLASSES:

            input_folder = INPUT_DIR / split / class_name

            output_folder = OUTPUT_DIR / split / class_name

            if not input_folder.exists():

                print("Missing folder:", input_folder)
                continue

            image_files = [
                f for f in input_folder.iterdir()
                if f.is_file()
                and f.suffix.lower() in SUPPORTED_FORMATS
            ]

            processed = 0
            failed = 0

            for image_file in image_files:

                output_file = output_folder / (
                    image_file.stem + ".png"
                )

                success = preprocess_image(
                    image_file,
                    output_file
                )

                if success:
                    processed += 1
                else:
                    failed += 1

            total_processed += processed
            total_failed += failed

            print(
                f"{class_name}: "
                f"{processed} processed, "
                f"{failed} failed"
            )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Total processed:", total_processed)
    print("Total failed:", total_failed)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    preprocess_dataset()
