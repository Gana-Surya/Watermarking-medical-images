# Known Limitations

1. **Embedding capacity trade-off (`526 / 1,311 = 40.12%` failed):**
   - `519` images fail because `LOW_SALIENCY_PERCENTILE = 40` + `11 × 11` morphological dilation consumes most foreground `4 × 4` blocks (mean `1,202.8` blocks excluded).
   - `3` images have `< 342` foreground blocks even before ROI masking.
   - `3` images produce flat zero Grad-CAM maps (`Te-me_0104`, `Te-me_0231`, `Te-no_0226`).
   - `1` image produces a `100.00%` foreground mask (`Te-me_0014`).
   - Passing `brain_mask` explicitly into `generate_roi_mask()` rescues `0 / 522` capacity failures.
2. **Semi-blind extraction dependency:** Extraction requires the reference ROI/brain mask coordinates and original watermark for verification.
3. **Sensitivity to high-severity signal-processing attacks:** Gaussian noise (`var ≥ 0.001`), median filtering (`3×3+`), and JPEG `QF ≤ 50` exceed the `±Δ/2 = ±6.0` parity-QIM decision margin.
4. **Geometric desynchronization:** Direct (unaligned) rotation and cropping shift the `4 × 4` block grid and yield `0/785` verification. Aligned cropping recovers `98.1%–100.0%`; aligned rotation recovers `12.2%–15.9%` due to interpolation distortion.
5. **Minor baseline BER (`0.0292%`):** Caused by float32-to-uint8 quantization rounding during watermarked image reconstruction.
6. **Public dataset duplicates & near-duplicates:** `216` exact-MD5 and `846` perceptual `dHash ≤ 4` overlapping test scans exist in the processed Kaggle dataset (documented in `CNN_Validation_Report.md`).
7. **Classical foreground mask (not clinical segmentation):** `src/brain_mask.py` uses Otsu thresholding + morphological closing, not clinician-annotated tumor masks.
8. **Harmless Streamlit deprecation notice:** `use_container_width=True` emits deprecation notices in Streamlit `1.49.1` with zero functional errors.
9. **Conference template adaptation:** `IEEE_Research_Paper_Final.docx` and `.pdf` follow generic IEEE two-column styling; adapt once the target conference template is finalized.
