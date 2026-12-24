
from pathlib import Path
from collections import Counter
from PIL import Image
import matplotlib

# Avoid Tkinter dependency
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_DIR / "data" / "brain_mri"
OUTPUT_PATH = PROJECT_DIR / "outputs"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

FORMATS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}


def inspect_split(split_name):

    split_path = DATASET_PATH / split_name
    images = []

    print(f"\n========== {split_name.upper()} ==========")

    if not split_path.exists():
        print("Folder not found:", split_path)
        return images

    for class_name in CLASSES:

        class_path = split_path / class_name

        if not class_path.exists():
            print(f"{class_name}: Folder missing")
            continue

        files = [
            f for f in class_path.iterdir()
            if f.is_file() and f.suffix.lower() in FORMATS
        ]

        print(f"{class_name}: {len(files)} images")
        images.extend(files)

    print("Total:", len(images))

    return images


def main():

    print("\nBRAIN MRI DATASET INSPECTION")
    print("Dataset location:", DATASET_PATH)

    training_images = inspect_split("Training")
    testing_images = inspect_split("Testing")

    all_images = training_images + testing_images

    if not all_images:
        print("No images found. Check dataset folder.")
        return

    dimensions = Counter()
    modes = Counter()
    valid_images = []

    print("\n========== IMAGE INFORMATION ==========")

    for file in all_images:

        try:
            with Image.open(file) as img:

                dimensions[img.size] += 1
                modes[img.mode] += 1
                valid_images.append(file)

        except Exception as e:
            print("Unreadable image:", file, e)

    print("\nTotal valid images:", len(valid_images))

    print("\nMost common image dimensions:")

    for size, count in dimensions.most_common(10):
        print(f"{size}: {count}")

    print("\nImage modes:")

    for mode, count in modes.items():
        print(f"{mode}: {count}")

    # Select samples from each training class
    samples = []

    for class_name in CLASSES:

        class_path = DATASET_PATH / "Training" / class_name

        if class_path.exists():

            files = [
                f for f in class_path.iterdir()
                if f.is_file() and f.suffix.lower() in FORMATS
            ]

            if files:
                samples.append(files[0])

    if samples:

        fig, axes = plt.subplots(
            1, len(samples),
            figsize=(4 * len(samples), 5)
        )

        if len(samples) == 1:
            axes = [axes]

        for ax, file in zip(axes, samples):

            with Image.open(file) as img:
                ax.imshow(img.convert("L"), cmap="gray")

            ax.set_title(file.parent.name)
            ax.axis("off")

        plt.suptitle("Brain MRI Dataset - Sample Images")
        plt.tight_layout()

        OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

        save_path = OUTPUT_PATH / "dataset_samples.png"

        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        print("\nSample visualization saved successfully!")
        print("Location:", save_path)


if __name__ == "__main__":
    main()
