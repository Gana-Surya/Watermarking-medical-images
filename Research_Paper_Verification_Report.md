# Research Paper Verification Report

All numerical claims in `IEEE_Research_Paper_Final.docx` and `IEEE_Research_Paper_Final.pdf` were loaded dynamically from executed, verified JSON/CSV outputs. Zero values were hardcoded or fabricated.

## 1. Source Artifacts Cross-Checked

- `research_paper/results/dataset_audit.json`
- `research_paper/results/cnn_verification_summary.json`
- `research_paper/results/data_leakage_impact.json`
- `research_paper/results/overall_metrics_summary.json`
- `research_paper/results/existing_runs_reverification.csv`
- `outputs/attack_evaluation/attack_results_summary.csv`
- `outputs/attack_evaluation/attack_results_detailed.csv`
- `outputs/attack_evaluation/attack_results_by_class.csv`
- `outputs/attack_evaluation/attack_evaluation_metadata.json`

## 2. Key Verified Experimental Values

| Metric | Verified Value | Source |
|---|---|---|
| Raw Dataset Total | 7,023 (5,712 Train / 1,311 Test) | `dataset_audit.json` |
| Processed Cross-Split Duplicate Groups | 189 (216 test scans) | `dataset_audit.json` |
| BrainTumorCNN Trainable Params | 98,148 | `cnn_verification_summary.json` |
| CNN Validation Accuracy (n=1,143) | 85.91% | `cnn_verification_summary.json` |
| CNN Held-Out Test Accuracy (n=1,311) | 83.07% | `cnn_verification_summary.json` |
| CNN Deduplicated Test Accuracy (n=1,095) | 86.39% | `data_leakage_impact.json` |
| Watermarking Capacity Succeeded / Total | 785 / 1,311 (59.88%) | `attack_evaluation_metadata.json` |
| Baseline Mean SSIM | 0.996656 | `attack_results_summary.csv` |
| Baseline Mean PSNR (dB) | 48.19 | `attack_results_summary.csv` |
| Baseline Mean BER (%) | 0.0292% | `attack_results_summary.csv` |
| Baseline Mean NC | 0.999694 | `attack_results_summary.csv` |
| JPEG QF=90 Mean NC / BER% | 0.9913 / 0.84% | `attack_results_summary.csv` |
| Salt-and-Pepper d=0.01 Mean NC / BER% | 0.9233 / 7.44% | `attack_results_summary.csv` |
| Gaussian Noise var=0.001 Mean NC / BER% | 0.5608 / 42.98% | `attack_results_summary.csv` |
| Median Filter 3x3 Mean NC / BER% | 0.5865 / 37.82% | `attack_results_summary.csv` |
| Rotation 5° Direct / Aligned BER% | 49.58% / 25.83% | `attack_results_summary.csv` |
| Cropping 5% Direct / Aligned BER% | 47.33% / 0.30% | `attack_results_summary.csv` |
| Cropping 30% Direct / Aligned BER% | 49.56% / 2.74% | `attack_results_summary.csv` |

## 3. Verification Checks Passed

- Original MRI, watermarked MRI, masks, and reference watermark files are untouched (SHA-256 verified).
- Extraction strictly reuses `src/extract_watermark.py::extract_watermark`.
- Verification strictly reuses `src/verify_watermark.py::verify_watermark`.
- Failed embedding samples are retained explicitly in overall evaluation denominators (`N = 1,311`).
- Direct and aligned geometric results are reported separately with zero artificial inflation.
- All 17 IEEE paper sections are included.
- Zero fabricated metrics, attack claims, or dataset statistics appear in the manuscript.
