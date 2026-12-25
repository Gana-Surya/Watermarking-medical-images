# Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM

An explainable, semi-blind medical image watermarking system for brain MRI scans combining **PyTorch CNN classification**, **Grad-CAM-based ROI protection**, **hybrid 4×4 Haar DWT–DCT parity-QIM watermarking**, **dataset-level robustness benchmarking (6 attacks / 32 conditions)**, and an interactive **Streamlit** web application.

**Repository:** https://github.com/Sucharitha255/Watermarking-medical-images.git

---

## 1. Research Motivation & Problem Statement

Sharing brain MRI scans across hospital PACS, cloud platforms, and teleradiology networks exposes diagnostic imagery to tampering, misattribution, and unauthorized modification. Conventional watermarking either embeds data indiscriminately over diagnostically critical tumor regions or relies on small curated benchmarks that conceal embedding-capacity failures.

## 2. Objectives

1. Classify brain MRI scans into four classes (`glioma`, `meningioma`, `notumor`, `pituitary`) using a lightweight CNN.
2. Identify and protect diagnostically salient regions using Grad-CAM heatmaps and morphological dilation.
3. Embed a `32×32` (`1,024`-bit) binary watermark strictly outside protected ROI blocks via Haar DWT–DCT parity-QIM.
4. Authenticate extracted watermarks using Normalized Correlation (`NC ≥ 0.80`) and Bit Error Rate (`BER ≤ 20.0%`).
5. Evaluate imperceptibility, capacity failures, and attack robustness transparently across all `1,311` held-out test MRIs.
6. Provide an interactive 10-section Streamlit web application verified in both Light and Dark themes.

## 3. Key Features

- **4-Class Brain MRI Classifier** (`BrainTumorCNN`, `98,148` trainable parameters).
- **Grad-CAM Explainability & Protected ROI Masking** (`model.features[12]`, `LOW_SALIENCY_PERCENTILE = 40`, `11×11` dilation).
- **Hybrid DWT–DCT–QIM Watermarking** (`4×4` blocks, `3` bits/block at AC `(0,1), (1,0), (1,1)`, `Δ = 12.0`).
- **6 Independent Attack Simulations / 32 Conditions** (`attack_simulation.py`, SHA-256 immutability verified).
- **Complete 10-Section Streamlit App** (`app.py`, Light & Dark themes verified **PASS** in Chromium).
- **Reproducible Research Outputs** (`Final_Research_Results/`, `IEEE_Research_Paper_Final.docx/.pdf`, `Presentation/`).

## 4. System Architecture & Methodology

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the complete mathematical and implementation specification:
1. Input MRI → Grayscale `224×224` preprocessing
2. `BrainTumorCNN` classification → softmax probabilities
3. Grad-CAM saliency map → dilated protected ROI mask
4. Approximate foreground brain mask (`src/brain_mask.py`)
5. 1-level Haar DWT → eligible non-ROI `4×4` DCT blocks → parity-QIM (`Δ = 12.0`)
6. Extraction & authentication (`NC ≥ 0.80` AND `BER ≤ 20.0%`)
7. Attack simulation & robustness analysis (`attack_simulation.py`)

## 5. Dataset Information

- **Source:** [Brain Tumor MRI Dataset (Kaggle — Masoud Nickparvar)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Total:** `7,023` MRI scans (`5,712` Training / `1,311` Testing)

| Class | Training | Testing | Total | Share |
|---|---:|---:|---:|---:|
| Glioma | 1,321 | 300 | 1,621 | 23.08% |
| Meningioma | 1,339 | 306 | 1,645 | 23.42% |
| Notumor | 1,595 | 405 | 2,000 | 28.48% |
| Pituitary | 1,457 | 300 | 1,757 | 25.02% |
| **Total** | **5,712** | **1,311** | **7,023** | **100.00%** |

> *Note:* Do **not** upload the full Kaggle dataset to GitHub (`data/` is excluded in `.gitignore`). Duplicate and perceptual near-duplicate findings are transparently documented in [CNN_Validation_Report.md](CNN_Validation_Report.md).

## 6. Verified Experimental Results

See [docs/EXPERIMENTAL_RESULTS.md](docs/EXPERIMENTAL_RESULTS.md) and `Final_Research_Results/` for all 12 tables and 8 × 300-DPI charts.

- **CNN Validation Accuracy (`n = 1,143`):** `85.91%`
- **CNN Held-Out Test Accuracy (live, `N = 1,311`):** **`83.0664%`** (`1,089 / 1,311`, Macro F1 **`0.8254`**, Weighted F1 **`0.8299`**)
  - Exact-MD5 dedup (`n = 1,095`): `86.39%` | Perceptually dedup `dHash > 4` (`n = 465`): `81.51%`
- **Embedding Outcomes (`N = 1,311`):** **`785` OK (`59.88%`)** | **`526` Failed (`40.12%`)** (`519` ROI-consumed capacity, `3` small foreground, `3` flat zero Grad-CAM, `1` `100%` foreground mask)
- **Baseline Imperceptibility & Recovery (`n = 785`):** Mean PSNR **`48.19 dB`**, Mean SSIM **`0.9967`**, Mean BER **`0.0292%`**, Mean NC **`0.9997`**
- **Robustness (`41,952` records = `1,311 × 32` conditions):**
  - JPEG `QF=90`: **`100.0%`** (`BER 0.84%`, `NC 0.9913`) | JPEG `QF=70`: **`74.1%`**
  - Salt-and-Pepper `d=0.01`: **`100.0%`** (`BER 7.44%`, `NC 0.9233`)
  - Aligned Cropping `5%–20%`: **`100.0%`** | `30%`: **`98.1%`**
  - Gaussian Noise (`var ≥ 0.001`), Median Filter (`3×3+`), and unaligned geometric attacks: **`0.0%`**

## 7. Known Limitations

See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) for the complete list, including the ROI-protection vs capacity trade-off (`526 / 1,311`), semi-blind extraction dependency, Kaggle near-duplicates, and sensitivity to Gaussian noise / median filtering.

## 8. Project Folder Structure

```text
├── app.py                              # 10-section Streamlit web application
├── attack_simulation.py                # 6 attack implementations + direct/aligned extraction
├── run_attack_evaluation.py            # Full 1,311 x 32 robustness benchmark
├── generate_robustness_charts.py       # 300-DPI robustness chart generator
├── build_final_ieee_paper.py           # Dynamic IEEE DOCX/PDF/HTML generator
├── test_attack_simulation.py           # Unit & SHA-256 immutability test suite
├── requirements.txt                    # Python dependencies
├── src/                                # Core ML, Grad-CAM, masking & watermarking modules
├── models/brain_mri_cnn.pth            # Trained PyTorch CNN weights (98,148 params)
├── docs/                               # Methodology, results, reproducibility, limitations
├── outputs/                            # Evaluation CSVs, charts, final_audit/
├── Final_Research_Results/             # 12 verified tables (XLSX/CSV/JSON/MD/PDF) + 8 charts
├── Final_Submission_Package/           # Organized paper, results, docs & presentation
├── research_paper/                     # Paper figures, JSON summaries, DOCX/HTML/PDF
├── IEEE_Research_Paper_Final.docx      # Final editable IEEE manuscript
├── IEEE_Research_Paper_Final.pdf       # Final rendered IEEE manuscript
└── CONTRIBUTING.md                     # Contribution & scientific integrity guidelines
```

## 9. Installation & Execution

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for full details.

```powershell
py -3 -m pip install -r requirements.txt
py -3 test_attack_simulation.py
py -3 -m streamlit run app.py
```

### Recommended Git Commands (Manual Review Before Pushing)

```powershell
git status
git add README.md CONTRIBUTING.md docs/ Final_Research_Results/ Final_Submission_Package/
git commit -m "Finalize verified research paper, results package, docs, and presentation"
# Push only after reviewing staged files and confirming remote permissions:
# git push origin main
```

## 10. License

No `LICENSE` file has been assigned automatically. For academic/open-source distribution, **MIT License** is recommended for the code (excluding the third-party Kaggle MRI dataset, which remains subject to its Kaggle terms).

## 11. Contributors

- **Datthi Sucharitha** (Lead Author)
- **Sateesh** (Co-author)
- **Karthikeya** (Co-author)
- **Gana Surya** (Co-author)

Department of Computer Science and Engineering (Artificial Intelligence and Machine Learning),  
**Anil Neerukonda Institute of Technology and Sciences**, Visakhapatnam, Andhra Pradesh, India.

## 12. Key References & Acknowledgements

- M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle, 2021.
- A. Al-Haj, "Combined DWT-DCT digital image watermarking," *J. Comput. Sci.*, 2007.
- B. Chen and G. W. Wornell, "Quantization index modulation," *IEEE Trans. Inf. Theory*, 2001.
- R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks," *Proc. IEEE ICCV*, 2017.
