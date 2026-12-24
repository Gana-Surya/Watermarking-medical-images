# Testing and Verification Report — Attack Simulation & Watermarking System

**Project:** Explainable Medical Image Watermarking for Brain MRI Images Using DCT-DWT-Based Watermarking and CNN-Based Classification  
**Evaluation Date:** 2026-12-23  
**Dataset:** Brain Tumor MRI Dataset (`data/processed_mri/Testing/`, `N = 1,311` images across 4 classes)

---

## 1. Module & Integration Verification Matrix

| Component / Test | Command / Method | Result | Evidence |
|---|---|---|---|
| Attack parameter validation & edge cases | `test_attack_simulation.py` | **PASS** | Rejects invalid variance, density, JPEG QF, crop %, even median kernel, unknown attack |
| Determinism, shape & `uint8` preservation (all 6 attacks × 23 severities) | `test_attack_simulation.py` | **PASS** | Identical outputs under fixed `seed=42`; all shapes `(224, 224)`, dtype `uint8` |
| Salt-and-Pepper density verification (`d = 0.10`) | `test_attack_simulation.py` | **PASS** | Changed pixel ratio `0.0885` (within expected bounds allowing matching 0/255 pixels) |
| Baseline reproduction (`Te-gl_0067`) | `test_attack_simulation.py` | **PASS** | Matches `outputs/evaluation/baseline_evaluation.csv` (`SSIM=0.992506`, `BER=0.0%`, `NC=1.0`, `|Δ| < 1e-6`) |
| SHA-256 immutability of original/watermarked MRIs, masks & watermark | `test_attack_simulation.py` | **PASS** | All file & array SHA-256 checksums identical before and after attacks |
| Existing `src/` embed → extract → verify → evaluate chain | Standalone Python check | **PASS** | `PSNR=48.1004 dB`, `SSIM=0.992506`, `BER=0.0%`, `NC=1.0`, `ROI unchanged=True` |
| Full dataset-level attack benchmark (`1,311` images × `32` conditions) | `run_attack_evaluation.py` | **PASS** | `41,952` detailed rows, `32` summary rows, runtime `2614.6 s` |
| Reference watermark consistency | `run_attack_evaluation.py` | **PASS** | Exact bit-for-bit match with `outputs/watermark/binary_watermark.npy` |
| Cross-verification of baseline subset (`785/1,311`) | Compare vs `overall_metrics_summary.json` | **PASS** | Identical status counts (`OK=785`, `FAILED_CAPACITY=522`, `FAILED_ROI_NONE=3`, `FAILED_BRAIN_MASK=1`); `SSIM=0.996656`, `BER=0.029235%`, `NC=0.999694` |
| Python syntax check (`app.py`, `attack_simulation.py`, scripts) | `python -m py_compile` | **PASS** | Zero syntax errors |
| Streamlit `AppTest` initial load & full interactive flow | `streamlit.testing.v1.AppTest` | **PASS** | Loaded with `0` exceptions; full pipeline + JPEG attack + Rotation (direct & aligned) + Run All Attacks (`32` conditions) passed with `0` exceptions |

---

## 2. Dataset-Level Embedding & Denominator Accounting (`N = 1,311`)

| Class | Total Test Images | Embedding Succeeded | Embedding Failed | Success Rate |
|---|---:|---:|---:|---:|
| Glioma | 300 | 144 | 156 | 48.0% |
| Meningioma | 306 | 198 | 108 | 64.7% |
| Notumor | 405 | 143 | 262 | 35.3% |
| Pituitary | 300 | 300 | 0 | 100.0% |
| **Total** | **1,311** | **785** | **526** | **59.9%** |

Failure breakdown (retained explicitly in `attack_results_detailed.csv` and `overall` denominators):
- `FAILED_CAPACITY`: `522` images (`< 342` eligible non-ROI foreground `4×4` blocks)
- `FAILED_ROI_NONE`: `3` images (flat/invalid Grad-CAM heatmap)
- `FAILED_BRAIN_MASK`: `1` image (`Te-me_0014`, foreground area `100.00%`)

---

## 3. CNN Classification Verification Summary

| Split | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Validation (20% of Training) | 1,143 | 85.91% | 0.8742 | 0.8564 | 0.8576 |
| Held-Out Testing | 1,311 | 83.07% | 0.8389 | 0.8262 | 0.8254 |
| Deduplicated Testing (no Training overlap) | 1,095 | 86.39% | — | — | — |

---

## 4. Key Robustness Evaluation Summary (`n = 785` embedded / `N = 1,311` total)

Verification criterion: `NC ≥ 0.80` AND `BER ≤ 20.0%`.

| Attack | Param | Align | Verified / n | Rate (emb) | Rate (all) | Mean SSIM | Mean BER (%) | Mean NC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| No Attack (Baseline) | 0 | none | 785/785 | 100.0% | 59.9% | 0.9967 | 0.03 | 0.9997 |
| Gaussian Noise | var=0.001 | direct | 0/785 | 0.0% | 0.0% | 0.7121 | 42.98 | 0.5608 |
| Gaussian Noise | var=0.005 | direct | 0/785 | 0.0% | 0.0% | 0.4492 | 50.62 | 0.4843 |
| Gaussian Noise | var=0.01 | direct | 0/785 | 0.0% | 0.0% | 0.3461 | 49.53 | 0.4948 |
| Gaussian Noise | var=0.02 | direct | 0/785 | 0.0% | 0.0% | 0.2575 | 50.13 | 0.4895 |
| Salt-and-Pepper Noise | d=0.01 | direct | 785/785 | 100.0% | 59.9% | 0.8212 | 7.44 | 0.9233 |
| Salt-and-Pepper Noise | d=0.03 | direct | 371/785 | 47.3% | 28.3% | 0.5673 | 19.53 | 0.7992 |
| Salt-and-Pepper Noise | d=0.05 | direct | 12/785 | 1.5% | 0.9% | 0.4219 | 27.13 | 0.7218 |
| Salt-and-Pepper Noise | d=0.10 | direct | 0/785 | 0.0% | 0.0% | 0.2321 | 39.33 | 0.5982 |
| JPEG Compression | QF=90 | direct | 785/785 | 100.0% | 59.9% | 0.9833 | 0.84 | 0.9913 |
| JPEG Compression | QF=70 | direct | 582/785 | 74.1% | 44.4% | 0.9527 | 17.04 | 0.8225 |
| JPEG Compression | QF=50 | direct | 0/785 | 0.0% | 0.0% | 0.9476 | 31.04 | 0.6755 |
| JPEG Compression | QF=30 | direct | 0/785 | 0.0% | 0.0% | 0.9247 | 43.00 | 0.5427 |
| Image Rotation | 5° | direct | 0/785 | 0.0% | 0.0% | 0.5665 | 49.58 | 0.4645 |
| Image Rotation | 5° | aligned | 102/785 | 13.0% | 7.8% | 0.9696 | 25.83 | 0.7305 |
| Image Rotation | 10° | direct | 0/785 | 0.0% | 0.0% | 0.4614 | 49.86 | 0.4615 |
| Image Rotation | 10° | aligned | 96/785 | 12.2% | 7.3% | 0.9542 | 26.58 | 0.7232 |
| Image Rotation | 15° | direct | 0/785 | 0.0% | 0.0% | 0.4063 | 49.76 | 0.4595 |
| Image Rotation | 15° | aligned | 107/785 | 13.6% | 8.2% | 0.9393 | 26.40 | 0.7254 |
| Image Rotation | 30° | direct | 0/785 | 0.0% | 0.0% | 0.3297 | 49.79 | 0.4481 |
| Image Rotation | 30° | aligned | 125/785 | 15.9% | 9.5% | 0.9073 | 25.25 | 0.7376 |
| Image Cropping | 5% | direct | 0/785 | 0.0% | 0.0% | 0.6445 | 47.33 | 0.4867 |
| Image Cropping | 5% | aligned | 785/785 | 100.0% | 59.9% | 0.9912 | 0.30 | 0.9969 |
| Image Cropping | 10% | direct | 0/785 | 0.0% | 0.0% | 0.4919 | 48.94 | 0.4664 |
| Image Cropping | 10% | aligned | 785/785 | 100.0% | 59.9% | 0.9779 | 0.58 | 0.9939 |
| Image Cropping | 20% | direct | 0/785 | 0.0% | 0.0% | 0.3620 | 49.50 | 0.4489 |
| Image Cropping | 20% | aligned | 785/785 | 100.0% | 59.9% | 0.9148 | 1.05 | 0.9888 |
| Image Cropping | 30% | direct | 0/785 | 0.0% | 0.0% | 0.2891 | 49.56 | 0.4328 |
| Image Cropping | 30% | aligned | 770/785 | 98.1% | 58.7% | 0.8435 | 2.74 | 0.9701 |
| Median Filtering | 3×3 | direct | 0/785 | 0.0% | 0.0% | 0.9513 | 37.82 | 0.5865 |
| Median Filtering | 5×5 | direct | 0/785 | 0.0% | 0.0% | 0.8719 | 48.66 | 0.4231 |
| Median Filtering | 7×7 | direct | 0/785 | 0.0% | 0.0% | 0.8080 | 49.12 | 0.3884 |

---

## 5. Honest Notes & Observed Issues

- **Streamlit deprecation warnings:** Existing `app.py` calls `use_container_width=True`, which emits harmless Streamlit deprecation notices (`width='stretch'` recommended in future releases). All UI functionality works cleanly with `0` exceptions.
- **Preserved `app.py` mask behavior:** `app.py` omits `brain_mask` when calling `generate_roi_mask()`, invoking its fallback Otsu foreground mask. This was preserved intentionally so all attack benchmark baselines remain identical to prior verified results.
- **High-severity attack failure causes:** Gaussian noise (`σ ≥ 8.07` gray levels at `var=0.001`), median filtering (`3×3`+), and JPEG (`QF ≤ 50`) exceed the `±Δ/2 = ±6.0` parity-QIM decision margin on `4×4` Haar-DCT AC coefficients. Direct geometric attacks fail purely from block-grid desynchronization.
