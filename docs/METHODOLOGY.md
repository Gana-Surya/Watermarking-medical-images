# Methodology

This document describes the **exact implemented pipeline** in `app.py` and `src/`.

## 1. Input & Preprocessing
- Input: Grayscale or RGB brain MRI converted to 2D grayscale (`uint8`).
- Resized to `224 × 224` (`cv2.INTER_AREA` in `src/` modules; `PIL.Image.resize` in `app.py`).
- CNN input normalized to `[0, 1]` `float32`.

## 2. Brain Tumor Classification (`src/classifier.py`, `src/gradcam.py`)
- Model: `BrainTumorCNN` (`98,148` trainable parameters).
- Architecture: 4 × (`Conv2d → BatchNorm2d → ReLU → MaxPool2d`) blocks (`1→16→32→64→128`), `AdaptiveAvgPool2d(1×1)`, `Dropout(0.3)`, `Linear(128→4)`.
- Classes: `glioma`, `meningioma`, `notumor`, `pituitary`.
- Training split: `data/processed_mri/Training/` only (`5,712` images; 80/20 stratified train/val split, `RANDOM_SEED = 42`). `Testing/` (`1,311` images) is never accessed during training or checkpoint selection.
- Checkpoint saved strictly when `val_acc > best_val_acc` (`models/brain_mri_cnn.pth`).

## 3. Grad-CAM & Protected ROI Masking (`src/gradcam.py`, `src/brain_mask.py`, `src/roi_generation.py`)
- Grad-CAM targets `model.features[12]` for the predicted class index.
- High-saliency protection: `LOW_SALIENCY_PERCENTILE = 40` protects the top 60% of positive activation values.
- Morphological expansion: `11 × 11` elliptical dilation (`~5` px border).
- Safety guards: Rejects flat/zero Grad-CAM maps (`max < 1e-8` or `std < 1e-8`) and invalid foreground masks (`< 5%` or `> 95%` area).
- Note: In `app.py`, `generate_roi_mask()` is called with `brain_mask=None`, triggering its built-in Otsu foreground fallback. Passing `brain_mask` explicitly was audited and rescues `0 / 522` capacity failures.

## 4. Hybrid DWT-DCT-QIM Watermark Embedding (`src/embed_watermark.py`)
- Watermark: `32 × 32` (`1,024`-bit) deterministic binary pattern (`outputs/watermark/binary_watermark.npy`).
- Decomposition: 1-level 2D Haar DWT (`pywt.dwt2`).
- Block selection: Non-overlapping `4 × 4` blocks on the `112 × 112` LL sub-band / mapped mask; any block touching a protected ROI pixel (`np.any(roi_block)`) is excluded. Eligible blocks require `>= 80%` foreground coverage.
- Capacity: `3` bits per block at DCT AC coefficients `(0,1)`, `(1,0)`, `(1,1)` → minimum **`ceil(1024 / 3) = 342` eligible blocks**.
- Embedding rule (parity-QIM, `Δ = 12.0`):
  - `q = round(c / Δ)`; adjust `q` to `q ± 1` (nearest) if `q mod 2 ≠ b`; `c' = q' × Δ`.

## 5. Extraction, Verification & Evaluation (`src/extract_watermark.py`, `src/verify_watermark.py`, `src/evaluate_watermark.py`)
- Extraction: `b̂ = round(ĉ / Δ) mod 2` from the same block coordinates.
- Quality metrics: MSE, PSNR (dB), SSIM.
- Recovery metrics: BER (`incorrect_bits / total_bits × 100%`) and Normalized Correlation (NC).
- Verification pass criterion: `NC ≥ 0.80` **AND** `BER ≤ 20.0%`.

## 6. Robustness Simulation (`attack_simulation.py`)
- Six attacks across **32 conditions**: Baseline (1), Gaussian Noise (4), Salt-and-Pepper Noise (4), JPEG Compression (4), Image Rotation (4 direct + 4 aligned), Image Cropping (4 direct + 4 aligned), and Median Filtering (3).
- Original MRI, watermarked MRI, masks, and reference watermark remain immutable (SHA-256 verified).
