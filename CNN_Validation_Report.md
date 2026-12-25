# CNN Classification Pipeline Validation & Leakage Report

**Project:** Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM  
**Audit Date:** 2026-12-24  
**Status:** **PASS (with transparently documented Kaggle dataset duplicate / perceptual-similarity warning)**  
**Machine-Readable Evidence:**
- `outputs/final_audit/cnn_live_verification.json`
- `outputs/final_audit/cnn_leakage_audit.json`
- `research_paper/results/cnn_verification_summary.json`
- `research_paper/results/dataset_audit.json`
- `research_paper/results/data_leakage_impact.json`

---

## 1. Architecture, Training Split & Checkpoint Verification

- **Model:** `BrainTumorCNN` (`src/gradcam.py`), `4` output classes (`glioma`, `meningioma`, `notumor`, `pituitary`)
- **Trainable parameters:** `98,148` (verified live)
- **Checkpoint path:** `models/brain_mri_cnn.pth` (loaded with `weights_only=True` in `eval()` mode)
- **Preprocessing:** Grayscale, resized to `224 × 224` (`cv2.INTER_AREA`), normalized to `[0, 1]` `float32`
- **Grad-CAM target layer:** `model.features[12]` (matches predicted class index)
- **Test-set isolation verified in `src/classifier.py`:**
  - `DATA_DIR = PROJECT_DIR / "data" / "processed_mri" / "Training"` (line 24) — `Testing/` is **never** accessed during training or model selection.
  - `RANDOM_SEED = 42` (line 34).
  - Checkpoint saved strictly on `if val_acc > best_val_acc:` (lines 311–320) using the 20% validation split of `Training/`.

## 2. Live Independent Verification Across All 1,311 Held-Out Test MRIs

| Metric | Live Recomputed Value | Saved Value | Abs Diff | Status |
|---|---:|---:|---:|---|
| Test Images Evaluated | `1,311` | `1,311` | `0` | **PASS** |
| Correct Predictions | `1,089` | `1,089` | `0` | **PASS** |
| Held-Out Test Accuracy | `83.0664%` | `83.0664%` | `0.00e+00` | **PASS** |
| Macro Precision | `0.8389` | `0.8389` | `< 1e-12` | **PASS** |
| Macro Recall | `0.8262` | `0.8262` | `< 1e-12` | **PASS** |
| Macro F1-Score | `0.8254` | `0.8254` | `< 1e-12` | **PASS** |
| Weighted F1-Score | `0.8299` | `0.8299` | `< 1e-12` | **PASS** |

### Held-Out Testing Confusion Matrix (`N = 1,311`)

Rows = True class, Columns = Predicted class (`glioma`, `meningioma`, `notumor`, `pituitary`):

```
[[207,  83,   1,   9],   # glioma (n=300)
 [  2, 227,  43,  34],   # meningioma (n=306)
 [  8,  26, 359,  12],   # notumor (n=405)
 [  0,   4,   0, 296]]   # pituitary (n=300)
```

### Validation Split (20% of Training, `n = 1,143`, from saved audit)

- Accuracy: `85.91%` (`982 / 1,143`)
- Macro Precision / Recall / F1: `0.8742 / 0.8564 / 0.8576`
- Weighted F1: `0.8610`

## 3. Exact & Perceptual Data Leakage Audit (`WARNING`)

Cross-split overlap was measured directly between `Training/` (`5,712`) and `Testing/` (`1,311`) using both exact MD5 hashes and 64-bit perceptual difference hashes (`dHash`, Hamming distance `≤ 4`):

| Dataset Variant | Exact MD5 Overlap (Test Scans) | Exact Cross-Class | Perceptual `dHash ≤ 4` Overlap (Test Scans) | Extra Beyond Exact | Perceptual Cross-Class |
|---|---:|---:|---:|---:|---:|
| Raw (`data/brain_mri/`) | `103` | `0` | `838` | `735` | `24` |
| Processed (`data/processed_mri/`) | `216` | `0` | `846` | `630` | `32` |

### Live CNN Accuracy by Leakage Subset (`data/processed_mri/Testing/`)

| Evaluation Subset | Sample Count (`n`) | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Full held-out test set | `1,311` | **`83.07%`** | `0.8254` |
| Exact-MD5 overlapping test scans | `216` | `66.20%` | `0.4370` |
| Exact-MD5 deduplicated test scans | `1,095` | `86.39%` | `0.8551` |
| Perceptual `dHash ≤ 4` overlapping test scans | `846` | `83.92%` | `0.8230` |
| **Strictly perceptually deduplicated (`dHash > 4`)** | **`465`** | **`81.51%`** | **`0.7875`** |

## 4. Scientific Suitability Assessment

- **Is the existing model suitable for scientific reporting?** **Yes — with transparent disclosure.**
  1. `Testing/` was strictly isolated during training and checkpoint selection (`src/classifier.py`).
  2. Exact MD5 duplicates (`216` scans) actually **reduce** reported accuracy (`66.20%` vs `86.39%`).
  3. Perceptual near-duplicates (`dHash ≤ 4`, `846` scans — inherent to the public Kaggle Brain Tumor MRI dataset containing visually similar/adjacent MRI slices) correspond to a modest **+2.41 percentage point** difference (`83.92%` vs `81.51%` on the `465` strictly dissimilar scans).
  4. Reporting all three numbers (`83.07%` full test, `86.39%` exact-deduplicated, `81.51%` perceptually deduplicated) ensures full scientific transparency without fabricating or silently replacing baseline results.
