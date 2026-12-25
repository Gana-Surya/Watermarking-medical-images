# Final Project Audit Summary

**Project:** Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM  
**Authors:** Datthi Sucharitha, Sateesh, Karthikeya, Gana Surya  
**Department:** Computer Science and Engineering (Artificial Intelligence and Machine Learning)  
**Institution:** Anil Neerukonda Institute of Technology and Sciences, Visakhapatnam, Andhra Pradesh, India  
**Final Closure Date:** 2026-12-24  
**Environment:** Windows 11, Python `3.13.7`, CPU (`torch 2.16.0+cpu`, `opencv-python 5.1.0`, `PyWavelets 1.10.0`, `scikit-image 0.26.0`, `streamlit 1.49.1`)

---

## 1. Final Closure Task Status Matrix

| Task | Status | Supporting Evidence |
|---|---|---|
| Stage 0 — Baseline preservation & SHA-256 checksums | **PASS** | `outputs/final_audit/backup_checksums.json` (`28` core files) |
| Task 1 — Independent dataset evaluation audit (`41,952` rows) | **PASS** | `outputs/final_audit/independent_metric_verification.csv`, `dataset_evaluation_audit.json`, `Evaluation_Consistency_Report.md` (`0` dupes, `0` NaN/Inf, max diff `≤ 7.11e-15`) |
| Task 2 — Root-cause investigation of all `526` embedding failures | **PASS** | `outputs/final_audit/embedding_failure_root_cause_analysis.csv` (`526` rows), `Embedding_Failure_Root_Cause_Analysis.md` (`519` ROI-consumed, `3` small FG, `3` flat Grad-CAM, `1` 100% FG mask) |
| Task 3 — All 6 attacks / 32 conditions validation | **PASS** | `outputs/final_audit/attack_validation_summary.csv`, `Attack_Validation_Report.md`, `test_attack_simulation.py` |
| Task 4 — CNN live verification & exact + perceptual leakage audit | **PASS** *(with dataset duplicate note)* | `outputs/final_audit/cnn_live_verification.json`, `outputs/final_audit/cnn_leakage_audit.json`, `CNN_Validation_Report.md` |
| Task 5 — Complete browser-based UI verification (Sections 1–10) | **PASS** | Live Chromium browser verification on `http://localhost:8501` (`0` functional errors, all 13 images, Vega chart, tables, metrics, download buttons verified; 2 CSS defects caught & fixed & re-verified **PASS**) |
| Task 6 — Dark-theme browser visual verification | **PASS** | Initial dark-theme browser test caught **6 contrast conflicts** caused by `@media (prefers-color-scheme: dark)` not matching a Light OS when switching Streamlit **Settings → Theme → Dark**. Fixed in `app.py` by removing hardcoded background/text overrides so Streamlit natively controls Light/Dark/System surfaces (keeping only theme-agnostic accents, translucent tints, and solid button contrast). Re-verified **PASS** across Sections 1–10 in Chromium (`final_step_65.png`). |
| Task 7 — Repository hygiene cleanup | **PASS** | Confirmed `0` code references to `main.py`, `src/evaluation.py`, `src/watermark.py`, `structure.txt`; backed up `structure.txt` to scratch; removed 3 empty placeholders, `structure.txt`, and local `__pycache__/` dirs; `0` secrets found |
| Task 8 — Final IEEE paper consistency check & DOCX/PDF | **PASS** | `IEEE_Research_Paper_Final.docx` (`4,041,259` B) & `IEEE_Research_Paper_Final.pdf` (`5,289,859` B, `%PDF-1.4`, `%%EOF` OK); synced to `research_paper/`; all claims match verified CSV/JSON outputs (no regeneration needed after closure check) |

---

## 2. CNN Data Leakage Investigation Outcome

- **Test-set isolation verified in `src/classifier.py`:** `Testing/` is **never** accessed during training or checkpoint selection (`DATA_DIR = data/processed_mri/Training`, `RANDOM_SEED = 42`, checkpoint saved strictly on `val_acc > best_val_acc`).
- **Exact MD5 & perceptual `dHash (Hamming <= 4)` overlap measured:**
  - Raw (`data/brain_mri/`): `103` exact-MD5 (`0` cross-class) / `838` perceptual (`24` cross-class)
  - Processed (`data/processed_mri/`): `216` exact-MD5 (`0` cross-class) / `846` perceptual (`32` cross-class)
- **Live CNN accuracy by subset (`data/processed_mri/Testing/`):**
  - Full held-out test set (`n = 1,311`): **`83.07%`** (`macro_f1 = 0.8254`)
  - Exact-MD5 overlapping (`n = 216`): **`66.20%`** vs exact-deduplicated (`n = 1,095`): **`86.39%`**
  - Perceptual `dHash <= 4` (`n = 846`): **`83.92%`** vs strictly perceptually deduplicated `dHash > 4` (`n = 465`): **`81.51%`**
- **Scientific suitability:** **Suitable for scientific reporting** with transparent disclosure. Exact duplicates lower accuracy rather than inflate it, and perceptual near-duplicates account for a modest **+2.41 pp** gap inherent to the public Kaggle dataset.

---

## 3. Browser UI Verification Outcome (`http://localhost:8501`)

- All **10 sections** visually inspected and functionally exercised (`glioma` / `Te-gl_0010.png` → **Run Complete MRI Analysis** → Sections 3–9 rendered with `PSNR 48.22 dB`, `SSIM 0.99809`, `NC 1.00000`, `BER 0.00%`, `ROI unchanged: Yes`).
- **Two CSS defects caught during browser inspection and fixed in `app.py`:**
  1. Main title top-edge clipping under Streamlit's top toolbar (`padding-top: 1.8rem → 4.2rem`) — **re-verified PASS**.
  2. Low-contrast active/focused button text (`:focus`, `:active`, `:focus-visible` now enforce `background: var(--app-primary); color: #FFFFFF;`) — **re-verified PASS**.

---

## 4. Remaining Warnings (Non-Blocking)

1. **Kaggle dataset near-duplicates:** Public dataset contains visually similar MRI slices (`846` test scans at `dHash <= 4`); documented transparently in `CNN_Validation_Report.md`.
2. **Harmless Streamlit deprecation notice:** `use_container_width=True` logs deprecation warnings (removed after 2025-12-31) with zero functional errors.
3. **Embedding capacity trade-off (`526 / 1,311`):** Genuine ROI-protection vs payload-capacity trade-off; intentionally preserved without weakening diagnostic ROI protection.
4. **Conference template:** Generic IEEE two-column styling; adapt once target conference is chosen.

---

## 5. Exact Files Changed / Removed / Added in Closure

- **Modified:** `app.py` (CSS variables + top padding + button focus/active contrast), `build_final_ieee_paper.py` (author block & exact affiliation), `CNN_Validation_Report.md` (and `outputs/final_audit/cnn_validation_report.md`), `Final_Project_Audit_Summary.md`, `Final_Project_Test_Report.md`, `IEEE_Research_Paper_Final.docx` / `.pdf` (synced to `research_paper/`).
- **Removed (unreferenced, recoverable via Git history):** `main.py` (0 B), `src/evaluation.py` (0 B), `src/watermark.py` (0 B), `structure.txt` (5.51 MB; backed up to scratch), local `__pycache__/` folders.
- **Generated:** `outputs/final_audit/cnn_leakage_audit.json`, `outputs/final_audit/cnn_live_verification.json`, `outputs/final_audit/backup_checksums.json`, `outputs/final_audit/dataset_evaluation_audit.json`, `outputs/final_audit/independent_metric_verification.csv`, `outputs/final_audit/embedding_failure_root_cause_analysis.csv`, `outputs/final_audit/attack_validation_summary.csv`, `Evaluation_Consistency_Report.md`, `Embedding_Failure_Root_Cause_Analysis.md`, `Attack_Validation_Report.md`, `Dataset_Statistics_Report.md`.

---

## 6. Exact Tests Executed & Outcomes

- `py -3 test_attack_simulation.py` — **PASS** (exit 0; baseline `Te-gl_0067` `|diff| < 1e-6`, 32 conditions, SHA-256 immutability).
- `py -3 -m py_compile app.py` — **PASS** (exit 0).
- `streamlit.testing.v1.AppTest` (Sections 1–10) — **PASS** (`0` exceptions).
- Live Chromium browser verification (`http://localhost:8501`, Sections 1–10 + CSS re-verification) — **PASS** (`0` errors; both CSS defects fixed and re-verified).
- `task1_cnn_leakage.py` (live MD5 + dHash audit & CNN subset eval on `N=1,311`) — **PASS** (exit 0).
- `task2_failure_investigation.py` (live CNN + Grad-CAM + ROI root-cause on `526` failures) — **PASS** (exit 0).
- `task3_task4_validation.py` (32 attack conditions + live CNN eval on `N=1,311`) — **PASS** (exit 0, `diff = 0.00e+00`).
- `task0_task1_audit.py` (SHA-256 backup + full `41,952`-row audit) — **PASS** (exit 0).
- `py -3 build_final_ieee_paper.py` — **PASS** (exit 0, valid DOCX + PDF).
