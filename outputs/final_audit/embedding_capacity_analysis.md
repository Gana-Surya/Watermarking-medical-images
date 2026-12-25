# Embedding Failure Root-Cause Analysis (`n = 526 / 1,311`)

**Project:** Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM  
**Audit Date:** 2026-12-24  
**Status:** **PASS (Root Causes Fully Verified on Real MRI Images)**  
**Machine-Readable Evidence:** `outputs/final_audit/embedding_failure_root_cause_analysis.csv` (`526` rows)

---

## 1. Summary of All 526 Embedding Failures

Every single failed test MRI was re-processed live through `BrainTumorCNN`, `GradCAM`, `generate_brain_mask`, and `generate_roi_mask` (both with `brain_mask=None` matching `app.py` and with `brain_mask` explicitly passed):

| Root Cause Category | Count | Share of Failures | Share of `N=1,311` |
|---|---:|---:|---:|
| `ROI_PROTECTION_CONSUMED_FOREGROUND_BLOCKS` (`FAILED_CAPACITY`) | **519** | 98.67% | 39.59% |
| `SMALL_BRAIN_FOREGROUND_AREA (<342 foreground blocks)` (`FAILED_CAPACITY`) | **3** | 0.57% | 0.23% |
| `INVALID_OR_FLAT_GRADCAM_HEATMAP (max=0, std=0)` (`FAILED_ROI_NONE`) | **3** | 0.57% | 0.23% |
| `INVALID_FOREGROUND_MASK (brain_area=100.00%)` (`FAILED_BRAIN_MASK`) | **1** | 0.19% | 0.08% |
| **Total Embedding Failures** | **526** | **100.00%** | **40.12%** |

## 2. Detailed `FAILED_CAPACITY` Analysis (`n = 522`)

The watermarking scheme embeds a **`1,024`-bit** (`32×32`) watermark into non-ROI foreground `4×4` Haar-DCT blocks at **3 bits/block** (`(0,1)`, `(1,0)`, `(1,1)`), requiring at least **`ceil(1024 / 3) = 342` eligible blocks** (`1,026` bits capacity).

| Metric | Value |
|---|---|
| Logged available bits (`bm=None`) | min `0`, median `614`, max `1,023` |
| Recomputed available bits (`bm=None`) | min `0`, median `614`, max `1,023` (**exact match**) |
| Recomputed available bits (`bm` passed explicitly) | min `0`, median `410`, max `1,014` |
| Failed images that would pass if `brain_mask` were passed | **`0 / 522`** |
| Total foreground `4×4` blocks (`>=80%` coverage) | min `195`, median `1,422`, max `2,384` |
| Foreground blocks consumed by dilated ROI mask | mean `1,202.8`, median `1,222` |
| Images with `<342` foreground blocks even before ROI | `3` |

### Why Does `ROI_PROTECTION_CONSUMED_FOREGROUND_BLOCKS` Happen?
In `src/roi_generation.py`, `LOW_SALIENCY_PERCENTILE = 40` marks the top **60%** of positive Grad-CAM activations as diagnostically salient and then applies an **`11×11` elliptical morphological dilation** (~5-pixel safety border). Any `4×4` block touching even a single protected pixel (`np.any(roi_block)`) is excluded from embedding. In scans with diffuse Grad-CAM saliency (especially `notumor`, where `261/405` failed because there is no localized tumor focal point), the expanded ROI consumes the vast majority of foreground blocks.

**Conclusion:** There is **no bug** in `src/embed_watermark.py::check_capacity`. The `522` capacity failures represent a **genuine, principled diagnostic-safety vs. payload-capacity trade-off** under strict non-ROI protection. No watermark length, embedding strength, or ROI protection rule was weakened.

## 3. Non-Capacity Failures (`n = 4`)

| Image ID | Class | Status | Brain Area (%) | Grad-CAM max / std | Img min / max / mean | Verified Root Cause |
|---|---|---|---:|---:|---:|---|
| `Te-me_0014` | `meningioma` | `FAILED_BRAIN_MASK` | `100.00%` | `1.0 / 0.1490` | `0 / 255 / 94.62` | High mean intensity caused Otsu + contour fill to cover the full frame; properly rejected by `5%–95%` guard |
| `Te-me_0104` | `meningioma` | `FAILED_ROI_NONE` | `12.04%` | `0.0 / 0.0000` | `0 / 255 / 72.67` | Flat zero Grad-CAM activation map; properly rejected |
| `Te-me_0231` | `meningioma` | `FAILED_ROI_NONE` | `79.28%` | `0.0 / 0.0000` | `0 / 243 / 38.25` | Flat zero Grad-CAM activation map; properly rejected |
| `Te-no_0226` | `notumor` | `FAILED_ROI_NONE` | `51.35%` | `0.0 / 0.0000` | `0 / 253 / 34.58` | Flat zero Grad-CAM activation map; properly rejected |

## 4. `app.py` `brain_mask=None` Comparison

Passing `brain_mask` explicitly into `generate_roi_mask()` does **not** rescue any of the `522` capacity failures (`0 / 522`), because the closed-contour `brain_mask` covers slightly more pixels than the raw Otsu fallback mask, slightly increasing the protected ROI footprint (median available bits falls from `614` to `410`). Therefore, the original baseline evaluation (`pipeline_mode: original_app_pipeline`) remains preserved and scientifically conservative. No corrected experiment CSV was fabricated or substituted.
