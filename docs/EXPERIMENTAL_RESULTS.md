# Experimental Results Summary

All numbers are independently verified against `outputs/attack_evaluation/attack_results_detailed.csv` (`41,952` rows), `outputs/final_audit/cnn_live_verification.json`, `outputs/final_audit/cnn_leakage_audit.json`, and `outputs/final_audit/embedding_failure_root_cause_analysis.csv`.

## 1. Dataset (`N = 7,023`)
| Class | Training | Testing | Total | Share |
|---|---:|---:|---:|---:|
| Glioma | 1,321 | 300 | 1,621 | 23.08% |
| Meningioma | 1,339 | 306 | 1,645 | 23.42% |
| Notumor | 1,595 | 405 | 2,000 | 28.48% |
| Pituitary | 1,457 | 300 | 1,757 | 25.02% |
| **Total** | **5,712** | **1,311** | **7,023** | **100.00%** |

## 2. CNN Classification (`BrainTumorCNN`, 98,148 parameters)
- **Validation (`n = 1,143`):** Accuracy `85.91%`, Macro F1 `0.8576`
- **Held-Out Testing (full, live, `N = 1,311`):** Accuracy **`83.0664%`** (`1,089 / 1,311`), Macro Precision `0.8389`, Macro Recall `0.8262`, Macro F1 **`0.8254`**, Weighted F1 **`0.8299`**
- **Duplicate/near-duplicate subsets (`processed_mri/Testing`):**
  - Exact-MD5 overlap (`n = 216`): `66.20%` | Exact-deduplicated (`n = 1,095`): `86.39%`
  - Perceptual `dHash ≤ 4` (`n = 846`): `83.92%` | Strictly dissimilar `dHash > 4` (`n = 465`): `81.51%`

## 3. Watermark Embedding Accounting (`N = 1,311`)
- **Succeeded (`OK`):** **`785`** (`59.88%`) — Glioma `144`, Meningioma `198`, Notumor `143`, Pituitary `300`
- **Failed:** **`526`** (`40.12%`) — `519` ROI-consumed foreground blocks, `3` small foreground area (`<342` blocks), `3` flat zero Grad-CAM maps, `1` `100%` foreground mask

## 4. Baseline Quality & Extraction (`n = 785` Embedded)
- Mean PSNR: **`48.19 dB`**
- Mean SSIM: **`0.9967`**
- Mean BER: **`0.0292%`**
- Mean NC: **`0.9997`**
- Verification: `785 / 785` (`100.0%` embedded / `59.9%` overall)

## 5. Attack Robustness Highlights (`n = 785` Embedded, 32 Conditions)
| Attack | Condition | Verified / 785 | Rate (emb) | Rate (all 1,311) | Mean SSIM | Mean BER% | Mean NC |
|---|---|---:|---:|---:|---:|---:|---:|
| JPEG Compression | QF=90 | 785/785 | 100.0% | 59.9% | 0.9833 | 0.84% | 0.9913 |
| JPEG Compression | QF=70 | 582/785 | 74.1% | 44.4% | 0.9527 | 17.04% | 0.8225 |
| Salt-and-Pepper | d=0.01 | 785/785 | 100.0% | 59.9% | 0.8212 | 7.44% | 0.9233 |
| Cropping (aligned) | 5%–20% | 785/785 | 100.0% | 59.9% | 0.9148–0.9912 | 0.30%–1.05% | 0.9888–0.9969 |
| Cropping (aligned) | 30% | 770/785 | 98.1% | 58.7% | 0.8435 | 2.74% | 0.9701 |
| Rotation (aligned) | 5°–30° | 96–125/785 | 12.2%–15.9% | 7.3%–9.5% | 0.9073–0.9696 | 25.25%–26.58% | 0.7232–0.7376 |
| Gaussian Noise | var ≥ 0.001 | 0/785 | 0.0% | 0.0% | 0.2575–0.7121 | 42.98%–50.62% | 0.4843–0.5608 |
| Median Filtering | 3×3–7×7 | 0/785 | 0.0% | 0.0% | 0.8080–0.9513 | 37.82%–49.12% | 0.3884–0.5865 |
| Direct Rotation / Crop | all | 0/785 | 0.0% | 0.0% | 0.2891–0.6445 | 47.33%–49.86% | 0.4328–0.4867 |

Full tables and 300-DPI charts are located in `Final_Research_Results/`.
