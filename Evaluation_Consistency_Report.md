# Evaluation Consistency Report

**Project:** Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM  
**Audit Date:** 2026-12-24  
**Status:** **PASS**  
**Machine-Readable Artifacts:**
- `outputs/final_audit/independent_metric_verification.csv` (`32` rows)
- `outputs/final_audit/dataset_evaluation_audit.json`
- `outputs/final_audit/backup_checksums.json` (`28` SHA-256 checksums)

---

## 1. Dataset Completeness & Integrity Checks

| Check | Expected | Actual | Status |
|---|---:|---:|---|
| Unique test MRI images | 1,311 | 1,311 | **PASS** |
| Attack conditions | 32 | 32 | **PASS** |
| Detailed CSV records | 41,952 | 41,952 | **PASS** |
| Duplicate `(image_id, attack_type, parameter, alignment_mode)` keys | 0 | 0 | **PASS** |
| Summary CSV rows | 32 | 32 | **PASS** |
| Class-wise summary CSV rows | 128 | 128 | **PASS** |
| Embedding status counts match `attack_evaluation_metadata.json` | Yes | Yes | **PASS** |
| NaN values in OK metric columns | 0 | 0 | **PASS** |
| Infinite values in OK metric columns | 0 | 0 | **PASS** |
| Out-of-range SSIM / BER% / NC / negative MSE | 0 | 0 | **PASS** |
| Bit-count mismatches (`matching + incorrect != total`) | 0 | 0 | **PASS** |
| BER formula mismatches (`|ber_fraction - incorrect/total| > 1e-9`) | 0 | 0 | **PASS** |
| Extraction failures among embedded (`OK`) images | 0 | 0 | **PASS** |

## 2. Independent Recomputation vs Saved Summary CSV

All `32` rows in `outputs/attack_evaluation/attack_results_summary.csv` and all `128` rows in `outputs/attack_evaluation/attack_results_by_class.csv` were recomputed directly from `outputs/attack_evaluation/attack_results_detailed.csv`:

| Metric | Max Absolute Difference | Status |
|---|---:|---|
| Mean SSIM | `1.11e-16` | **PASS** |
| Mean PSNR (dB) | `3.55e-15` | **PASS** |
| Mean BER (%) | `7.11e-15` | **PASS** |
| Mean NC | `1.11e-16` | **PASS** |
| Verification rate (embedded, `n=785`) | `1.42e-14` | **PASS** |
| Verification rate (overall, `N=1,311`) | `0.00e+00` | **PASS** |
| Summary count mismatches | `0` | **PASS** |
| Class-wise summary mismatches | `0` | **PASS** |

## 3. Denominator & Status Accounting

- **Total test MRIs:** `1,311` (`glioma`: 300, `meningioma`: 306, `notumor`: 405, `pituitary`: 300)
- **Embedding succeeded (`OK`):** `785` (`59.88%`)
- **Embedding failed:** `526` (`40.12%` — `FAILED_CAPACITY`: `522`, `FAILED_ROI_NONE`: `3`, `FAILED_BRAIN_MASK`: `1`)
- **Attack-robustness denominator:** `n = 785` successfully embedded images (embedding failures are **not** counted as attack failures)
- **End-to-end overall denominator:** `N = 1,311` total test images (reported separately as `verification_success_rate_overall_pct`)
- **Watermark bit length:** `1,024` bits (`32×32`) verified uniform across all `OK` rows
