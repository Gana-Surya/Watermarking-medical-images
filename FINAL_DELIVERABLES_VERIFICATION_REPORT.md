# Final Deliverables Verification Report

**Project:** Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM  
**Authors:** Datthi Sucharitha, Sateesh, Karthikeya, Gana Surya  
**Department:** Computer Science and Engineering (Artificial Intelligence and Machine Learning)  
**Institution:** Anil Neerukonda Institute of Technology and Sciences, Visakhapatnam, Andhra Pradesh, India  
**Verification Date:** 2026-12-25  
**Conference Status:** To be decided *(generic IEEE two-column formatting; **not** claimed compliant with an unselected conference's official template)*

---

## 1. Cross-Checked Source-of-Truth Files

- `outputs/attack_evaluation/attack_results_detailed.csv` (`41,952` records = `1,311 × 32`)
- `outputs/attack_evaluation/attack_results_summary.csv` (`32` rows)
- `outputs/attack_evaluation/attack_results_by_class.csv` (`128` rows)
- `outputs/final_audit/embedding_failure_root_cause_analysis.csv` (`526` rows)
- `outputs/final_audit/cnn_live_verification.json` (`N = 1,311`, live exact match)
- `outputs/final_audit/cnn_leakage_audit.json` (exact MD5 + perceptual `dHash ≤ 4`)
- `research_paper/results/dataset_audit.json`
- `research_paper/results/cnn_verification_summary.json`

## 2. Final Deliverables Inventory & Verification Status

| Deliverable | Path | Integrity Check | Status |
|---|---|---|---|
| IEEE Paper DOCX | `Final_Submission_Package/Research_Paper/IEEE_Research_Paper_Final.docx` | Opens cleanly (`112` paras, `9` tables, `10` images; verified author block) | **PASS** |
| IEEE Paper PDF | `Final_Submission_Package/Research_Paper/IEEE_Research_Paper_Final.pdf` | Valid `%PDF-1.4`, `%%EOF` OK (`5,289,859` B) | **PASS** |
| Results Excel | `Final_Submission_Package/Research_Results/Final_Results_Tables.xlsx` | Opens cleanly (`12` sheets, Tables 1–12) | **PASS** |
| Results CSV | `Final_Submission_Package/Research_Results/Final_Results_Tables.csv` | `32` attack conditions | **PASS** |
| Results JSON | `Final_Submission_Package/Research_Results/Final_Results_Summary.json` | Exact match vs raw CSV/JSON | **PASS** |
| Results Report MD | `Final_Submission_Package/Research_Results/Final_Results_Report.md` | All tables + denominators | **PASS** |
| Results Report PDF | `Final_Submission_Package/Research_Results/Final_Results_Report.pdf` | Valid `%PDF-1.4`, `%%EOF` OK (`1,273,532` B) | **PASS** |
| 8 × 300-DPI Charts | `Final_Submission_Package/Research_Results/charts/` | All 8 PNGs generated at 300 DPI | **PASS** |
| GitHub Docs | `Final_Submission_Package/GitHub_Documentation/` | `README.md`, `CONTRIBUTING.md`, `requirements.txt`, `.gitignore`, `docs/*.md` | **PASS** |
| Presentation PPTX | `Final_Submission_Package/Presentation/Watermarking_Medical_Images_Presentation.pptx` | Opens cleanly (`15` widescreen slides with embedded charts & speaker notes) | **PASS** |
| Speaker Notes DOCX | `Final_Submission_Package/Presentation/Presentation_Speaker_Notes.docx` | Opens cleanly (`35` paras, notes for Slides 1–15) | **PASS** |

## 3. Verified Numerical Consistency Across All Four Deliverables

| Metric | Verified Value | Match Across Paper / Results / README / PPTX |
|---|---|---|
| Dataset Total (Train / Test) | `7,023` (`5,712` / `1,311`) | **YES** |
| `BrainTumorCNN` Parameters | `98,148` trainable | **YES** |
| CNN Validation Accuracy (`n=1,143`) | `85.91%` | **YES** |
| CNN Held-Out Test Accuracy (`N=1,311`) | `83.0664%` (`1,089 / 1,311`) | **YES** |
| CNN Macro F1 / Weighted F1 | `0.8254` / `0.8299` | **YES** |
| Exact-MD5 / Perceptual `dHash ≤ 4` Overlap | `216` / `846` processed test scans | **YES** *(disclosed in docs, results, PPTX & `CNN_Validation_Report.md`)* |
| Embedding Succeeded / Failed (`N=1,311`) | `785` (`59.88%`) / `526` (`40.12%`) | **YES** |
| Baseline PSNR / SSIM / BER / NC (`n=785`) | `48.19 dB` / `0.9967` / `0.0292%` / `0.9997` | **YES** |
| Attack Conditions / Records | `32` / `41,952` | **YES** |
| JPEG `QF=90` / `QF=70` Verification (`n=785`) | `100.0%` / `74.1%` | **YES** |
| Salt-and-Pepper `d=0.01` (`n=785`) | `100.0%` | **YES** |
| Aligned Cropping `5%–20%` / `30%` (`n=785`) | `100.0%` / `98.1%` | **YES** |

## 4. Files Created / Updated & Safety Checks

- **Created:** `Final_Research_Results/*`, `Final_Submission_Package/*`, `CONTRIBUTING.md`, `docs/METHODOLOGY.md`, `docs/EXPERIMENTAL_RESULTS.md`, `docs/REPRODUCIBILITY.md`, `docs/KNOWN_LIMITATIONS.md`, `FINAL_DELIVERABLES_VERIFICATION_REPORT.md`.
- **Updated:** `README.md`.
- **Unchanged (preserved):** All `src/` watermarking/CNN/Grad-CAM/masking modules, `models/brain_mri_cnn.pth`, `outputs/attack_evaluation/*`, `IEEE_Research_Paper_Final.docx/.pdf`.
- **License note:** No `LICENSE` file was silently assigned; **MIT License** is recommended in `README.md` for code only (excluding the third-party Kaggle dataset).
- **No `git push` executed** — awaiting your explicit approval.

## 5. Remaining Tasks Requiring User Approval / Selection

1. Choose the target IEEE conference and adapt `IEEE_Research_Paper_Final.docx` to its official template if required.
2. Approve and add a `LICENSE` file (MIT recommended for project code).
3. Review `git status` and approve committing/pushing to `https://github.com/Sucharitha255/Watermarking-medical-images.git`.
