# Final Project Test & Verification Report

**Project:** Explainable Medical Image Watermarking for Brain MRI Images Using DCT-DWT-Based Watermarking and CNN-Based Classification  
**Report Date:** 2026-12-24  
**Workspace:** `c:\Users\GANA SURYA\OneDrive\Desktop\Medical`  
**Verification Environment (current transfer machine):** Windows 11, Python `3.13.7` (`numpy`, `pandas`, `matplotlib`, `seaborn`, `pillow`, `scipy`, `scikit-learn`, `streamlit`, `python-docx`, MS Word 16.0 / Edge headless)

---

## 1. Continuation Audit Summary

On takeover from the previous Anti Gravity account, no background Python process was running. Full inspection of the project folder confirmed that the complete dataset-level attack benchmark (`1,311` images × `32` conditions = `41,952` rows, runtime `2,614.6 s`) had **already finished successfully** and written its primary CSV, metadata, and 300-DPI chart outputs.

Remaining gaps identified and completed in this continuation session:
1. Full mathematical cross-check of `attack_results_detailed.csv` vs `attack_results_summary.csv`, `attack_results_by_class.csv`, and `attack_evaluation_metadata.json`.
2. Generation of `outputs/attack_evaluation/attack_failure_analysis.csv` (`552` rows: `526` embedding-failure images + `26` attack-level verification-failure rows).
3. Generation of `outputs/attack_evaluation/evaluation_manifest.json` with SHA-256 checksums for `13` core artifacts.
4. Quantitative capacity-failure breakdown (available bits/blocks vs required `1,024` bits / `342` `4×4` blocks).
5. Correction of the placeholder author block in `build_final_ieee_paper.py` to the actual authors (`Datthi Sucharitha`, `Sateesh`, `Karthikeya`, `Gana Surya`, Dept. of Computer Science (AI & ML), Anil Neerukonda Institute of Technology and Sciences, Visakhapatnam, India), followed by regeneration of `IEEE_Research_Paper_Final.docx` and `research_paper/IEEE_Research_Paper_Final.html`.
6. Generation and verification of `IEEE_Research_Paper_Final.pdf` (`5,289,788` bytes, valid `%PDF-1.4`).
7. Synchronization of both `IEEE_Research_Paper_Final.docx` and `IEEE_Research_Paper_Final.pdf` into `research_paper/`.
8. Generation of `Dataset_Statistics_Report.md` and this `Final_Project_Test_Report.md`.

---

## 2. Verification Matrix

### A. Verified Directly in This Session

| Check | Method | Result | Evidence |
|---|---|---|---|
| No orphaned evaluation process | `Get-Process python*` | **PASS** | 0 running python processes |
| Detailed CSV completeness | Python/pandas audit | **PASS** | `41,952` rows = `1,311` unique `image_id` × `32` conditions |
| Status counts vs metadata | Python/pandas audit | **PASS** | Exact match: `OK=785`, `FAILED_CAPACITY=522`, `FAILED_ROI_NONE=3`, `FAILED_BRAIN_MASK=1` |
| Summary CSV arithmetic cross-check | Recompute means & verification counts from detailed CSV | **PASS** | All `32` rows match; max abs diff: `SSIM=1.11e-16`, `BER=7.11e-15`, `NC=1.11e-16` |
| Class-wise CSV completeness | Python/pandas audit | **PASS** | `128` rows (`4` classes × `32` conditions) |
| Missing/NaN metrics on OK rows | Python/pandas audit | **PASS** | `0` NaN values in `ssim_orig_vs_attacked`, `nc`, `ber_percent`, `verification_passed`; `0` extraction failures |
| Failure analysis CSV generated | `verify_and_manifest.py` | **PASS** | `outputs/attack_evaluation/attack_failure_analysis.csv` (`552` rows) |
| Evaluation manifest generated | `verify_and_manifest.py` | **PASS** | `outputs/attack_evaluation/evaluation_manifest.json` (`13` SHA-256 checksums) |
| Chart resolution check (all 6 charts) | `PIL.Image` DPI inspection | **PASS** | All 6 PNGs in `outputs/attack_evaluation/charts/` are **300 DPI** (`299.9994`) |
| IEEE DOCX rebuilt & author block checked | `build_final_ieee_paper.py` + `python-docx` | **PASS** | `4,041,240` bytes; `112` paragraphs, `9` tables, `10` embedded images; Table 0 contains all 4 authors, dept, ANITS, Visakhapatnam |
| IEEE PDF generated & validated | Edge headless via `build_final_ieee_paper.py` | **PASS** | `IEEE_Research_Paper_Final.pdf`, `5,289,788` bytes, header `%PDF-1.4` |
| Research paper artifacts synced | File copy | **PASS** | Root and `research_paper/` copies of DOCX and PDF match |

### B. Previously Verified Tests & Environment Note

The prior account recorded passing results in `outputs/attack_evaluation/TESTING_AND_VERIFICATION_REPORT.md` for:
- `test_attack_simulation.py` (parameter validation, determinism, density, baseline reproduction, SHA-256 immutability)
- `src/` embed → extract → verify → evaluate chain
- `run_attack_evaluation.py` (`41,952` rows, `2,614.6 s`)
- `python -m py_compile` syntax checks
- Streamlit `AppTest` full interactive flow (`0` exceptions)

> **Environment Note (Honest Reporting):** On the current transfer machine (`Python 3.13.7`), `cv2` (`opencv-python`), `pywt` (`PyWavelets`), `skimage` (`scikit-image`), and `torch` are **not currently installed** in the default Python environment, so re-running `test_attack_simulation.py` failed with `ModuleNotFoundError: No module named 'cv2'`. We intentionally did **not** claim `test_attack_simulation.py` or Streamlit `AppTest` were re-executed on this machine. To re-run live inference/UI tests locally, install the missing packages from `requirements.txt` into a virtual environment and run:
> ```powershell
> py -3 -m pip install -r requirements.txt
> py -3 test_attack_simulation.py
> py -3 -m streamlit run app.py
> ```

---

## 3. Deliverable Checklist

- [x] `outputs/attack_evaluation/attack_results_detailed.csv` (`41,952` rows)
- [x] `outputs/attack_evaluation/attack_results_summary.csv` (`32` rows)
- [x] `outputs/attack_evaluation/attack_results_by_class.csv` (`128` rows)
- [x] `outputs/attack_evaluation/attack_failure_analysis.csv` (`552` rows)
- [x] `outputs/attack_evaluation/attack_evaluation_metadata.json`
- [x] `outputs/attack_evaluation/evaluation_manifest.json` (`13` SHA-256 entries)
- [x] 6 × 300-DPI robustness charts in `outputs/attack_evaluation/charts/`
- [x] `IEEE_Research_Paper_Final.docx` (and `research_paper/IEEE_Research_Paper_Final.docx`)
- [x] `IEEE_Research_Paper_Final.pdf` (and `research_paper/IEEE_Research_Paper_Final.pdf`)
- [x] `Research_Paper_Verification_Report.md`
- [x] `Dataset_Statistics_Report.md`
- [x] `Final_Project_Test_Report.md`
