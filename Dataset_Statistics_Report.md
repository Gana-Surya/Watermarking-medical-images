# Dataset Statistics Report

**Project:** Explainable Medical Image Watermarking for Brain MRI Images Using DCT-DWT-Based Watermarking and CNN-Based Classification  
**Dataset:** Brain Tumor MRI Dataset (Kaggle)  
**Primary Sources:** `research_paper/results/dataset_audit.json`, `research_paper/results/data_leakage_impact.json`, `research_paper/results/cnn_verification_summary.json`, `outputs/attack_evaluation/attack_evaluation_metadata.json`, `outputs/attack_evaluation/attack_failure_analysis.csv`

---

## 1. Raw and Processed Dataset Distribution

Both the raw dataset (`data/brain_mri/`) and preprocessed dataset (`data/processed_mri/`) contain **7,023** MRI scans across 4 classes:

| Class | Training | Testing | Total | Share of Total |
|---|---:|---:|---:|---:|
| Glioma | 1,321 | 300 | 1,621 | 23.08% |
| Meningioma | 1,339 | 306 | 1,645 | 23.42% |
| Notumor | 1,595 | 405 | 2,000 | 28.48% |
| Pituitary | 1,457 | 300 | 1,757 | 25.02% |
| **Total** | **5,712** | **1,311** | **7,023** | **100.00%** |

- Raw dataset share: Training **81.33%** (5,712) / Testing **18.67%** (1,311).
- CNN Validation split (20% of Training): **1,143** images (glioma: 264, meningioma: 268, notumor: 319, pituitary: 292).

---

## 2. Duplicate & Cross-Split Leakage Audit

| Dataset Variant | Cross-Split Duplicate Groups | Cross-Class Duplicate Groups |
|---|---:|---:|
| Raw (`data/brain_mri/`) | 79 | 0 |
| Processed (`data/processed_mri/`) | 189 | 0 |

### Impact on Held-Out Testing Accuracy (`BrainTumorCNN`, 98,148 trainable parameters)

| Evaluation Subset | Sample Count | Accuracy |
|---|---:|---:|
| Full Held-Out Testing Set | 1,311 | 83.07% (1,089 / 1,311) |
| Duplicate-Overlapping Test Scans | 216 | 66.20% |
| Deduplicated Test Scans (no Training overlap) | 1,095 | 86.39% |
| Validation Split (20% of Training) | 1,143 | 85.91% (982 / 1,143) |

> **Key Finding:** The 189 cross-split duplicate groups affect 216 test scans (`216 / 1,311 = 16.48%`). Importantly, duplicate-overlapping scans actually exhibit *lower* accuracy (`66.20%`) than non-overlapping scans (`86.39%`), so reported full test accuracy (`83.07%`) is conservative rather than inflated by leakage.

---

## 3. Watermark Embedding Capacity Accounting (Testing Set, `N = 1,311`)

The watermarking algorithm embeds a **1,024-bit** binary watermark (`32×32`) into non-ROI foreground `4×4` Haar-DCT blocks at **3 bits per block**, requiring at least **`ceil(1024 / 3) = 342` eligible blocks** (`1,026` bit capacity).

| Class | Total Test Images | Embedding Succeeded (`OK`) | `FAILED_CAPACITY` | `FAILED_ROI_NONE` | `FAILED_BRAIN_MASK` | Success Rate |
|---|---:|---:|---:|---:|---:|---:|
| Glioma | 300 | 144 | 156 | 0 | 0 | 48.0% |
| Meningioma | 306 | 198 | 105 | 2 | 1 | 64.7% |
| Notumor | 405 | 143 | 261 | 1 | 0 | 35.3% |
| Pituitary | 300 | 300 | 0 | 0 | 0 | 100.0% |
| **Total** | **1,311** | **785** | **522** | **3** | **1** | **59.88%** |

### Embedding Capacity Failure Distribution (`FAILED_CAPACITY`, `n = 522`)

Overall across the 522 capacity-limited images (required: `1,024` bits / `342` eligible `4×4` blocks):
- Available bits: **min = 0**, **median = 613**, **mean = 574.5**, **max = 1,023**
- Available blocks (`bits / 3`): **min = 0**, **median = 204**, **mean = 191.5**, **max = 341**

| Class | Failed Count | Min Available Bits | Median Available Bits | Max Available Bits |
|---|---:|---:|---:|---:|
| Glioma | 156 | 57 | 712 | 1,005 |
| Meningioma | 105 | 24 | 795 | 1,023 |
| Notumor | 261 | 0 | 399 | 1,023 |

### Non-Capacity Embedding Failures (`n = 4`)

- `FAILED_ROI_NONE` (`n = 3`):
  - `Te-me_0104` (`meningioma`) — ROI mask generation returned `None`
  - `Te-me_0231` (`meningioma`) — ROI mask generation returned `None`
  - `Te-no_0226` (`notumor`) — ROI mask generation returned `None`
- `FAILED_BRAIN_MASK` (`n = 1`):
  - `Te-me_0014` (`meningioma`) — Invalid foreground mask area: `100.00%`

> **Methodology Note:** All 526 failed embedding samples are retained explicitly in `outputs/attack_evaluation/attack_results_detailed.csv`, `outputs/attack_evaluation/attack_failure_analysis.csv`, and overall evaluation denominators (`N = 1,311`). No algorithm parameters were altered to artificially inflate capacity.

---

## 4. Known Technical Issues & Their Impact

1. **`brain_mask` omission in `app.py`:** One Streamlit workflow omits `brain_mask` when calling `generate_roi_mask()`, triggering fallback Otsu foreground masking. Preserved intentionally in the benchmark (`pipeline_mode: "original_app_pipeline (brain_mask=None in generate_roi_mask)"`) for exact reproducibility against baseline results.
2. **Inline duplication in `app.py`:** Some embedding/extraction/evaluation logic is duplicated inline in `app.py` rather than delegating solely to `src/`.
3. **Cross-split dataset duplicates:** Documented quantitatively above (79 raw groups, 189 processed groups affecting 216 test scans).
4. **Embedding capacity shortfall:** 522 of 1,311 test scans (39.82%) fall below the 342-block (1,024-bit) threshold due to smaller non-ROI foreground area after Grad-CAM ROI masking, especially in `notumor` (261/405 failed) and `glioma` (156/300 failed).
5. **Minor baseline BER from float32-to-uint8 quantization:** Baseline mean BER across 785 embedded images is `0.0292%` (mean NC = `0.999694`), with tiny non-zero bit errors in a small fraction of images caused by rounding between float32 transform outputs and uint8 image storage.
