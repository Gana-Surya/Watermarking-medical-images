
from pathlib import Path
import numpy as np
import cv2

BASE_DIR = Path(__file__).resolve().parents[1]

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

BLOCK_SIZE = 8

mri = cv2.imread(str(MRI_PATH), cv2.IMREAD_GRAYSCALE)
roi = np.load(ROI_PATH)
brain = cv2.imread(str(BRAIN_PATH), cv2.IMREAD_GRAYSCALE)

if mri is None or brain is None:
    raise FileNotFoundError("MRI or brain mask not found.")

roi = (roi > 0).astype(np.uint8)
brain = (brain > 0).astype(np.uint8)

print("\n========== MASK COVERAGE ==========")

print("MRI dimensions:", mri.shape)
print("ROI pixels:", np.sum(roi))
print("Brain pixels:", np.sum(brain))
print("ROI percentage:", np.mean(roi) * 100)
print("Brain percentage:", np.mean(brain) * 100)

print("\n========== BLOCK ANALYSIS ==========")

total_blocks = 0
roi_free_blocks = 0
brain_blocks = {t: 0 for t in
                [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]}

height, width = mri.shape

for y in range(0, height, BLOCK_SIZE):
    for x in range(0, width, BLOCK_SIZE):

        total_blocks += 1

        r = roi[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]
        b = brain[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

        if np.any(r):
            continue

        roi_free_blocks += 1

        coverage = np.mean(b)

        for threshold in brain_blocks:
            if coverage >= threshold:
                brain_blocks[threshold] += 1

print("Total blocks:", total_blocks)
print("ROI-free blocks:", roi_free_blocks)

for threshold, count in brain_blocks.items():
    print(
        f"Brain threshold {threshold:.2f}: "
        f"{count} blocks | {count * 4} bits"
    )

print("\nRequired blocks: 256")
print("==================================")
