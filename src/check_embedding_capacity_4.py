
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MRI_PATH = BASE_DIR / "data" / "processed_mri" / "Testing" / "glioma" / "Te-gl_0067.png"
ROI_PATH = BASE_DIR / "outputs" / "roi_masks" / "Te-gl_0067_roi.npy"
BRAIN_PATH = BASE_DIR / "outputs" / "brain_masks" / "Te-gl_0067.png"

BLOCK_SIZE = 4
BRAIN_THRESHOLD = 0.80
BITS_PER_BLOCK = 3

mri = cv2.imread(str(MRI_PATH), cv2.IMREAD_GRAYSCALE)
roi = np.load(ROI_PATH)
brain = cv2.imread(str(BRAIN_PATH), cv2.IMREAD_GRAYSCALE)

if mri is None or brain is None:
    raise FileNotFoundError("MRI or brain mask not found.")

if mri.shape != roi.shape or mri.shape != brain.shape:
    raise ValueError("Image and mask dimensions do not match.")

roi = (roi > 0).astype(np.uint8)
brain = (brain > 0).astype(np.uint8)

height, width = mri.shape

eligible_blocks = 0
roi_rejected = 0
brain_rejected = 0

for y in range(0, height, BLOCK_SIZE):
    for x in range(0, width, BLOCK_SIZE):

        roi_block = roi[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]
        brain_block = brain[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

        if np.any(roi_block):
            roi_rejected += 1
            continue

        coverage = np.mean(brain_block)

        if coverage < BRAIN_THRESHOLD:
            brain_rejected += 1
            continue

        eligible_blocks += 1

capacity = eligible_blocks * BITS_PER_BLOCK

print("\n========== 4x4 CAPACITY ANALYSIS ==========")
print("MRI dimensions:", mri.shape)
print("Block size:", BLOCK_SIZE)
print("Bits per block:", BITS_PER_BLOCK)
print("Total blocks:", (height // 4) * (width // 4))
print("ROI rejected:", roi_rejected)
print("Brain rejected:", brain_rejected)
print("Eligible blocks:", eligible_blocks)
print("Available capacity:", capacity)
print("Required capacity: 1024 bits")

if capacity >= 1024:
    print("\nSUCCESS: Sufficient embedding capacity!")
else:
    print("\nINSUFFICIENT CAPACITY: Further adjustment required.")

print("==========================================")
