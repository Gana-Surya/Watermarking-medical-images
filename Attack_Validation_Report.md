# Attack Validation Report (All 6 Attacks / 32 Conditions)

**Project:** Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM  
**Audit Date:** 2026-12-24  
**Status:** **PASS**  
**Machine-Readable Evidence:** `outputs/final_audit/attack_validation_summary.csv` (`32` rows)

---

## 1. Verified Experimental Setup

- **Source implementation:** `attack_simulation.py` (unit-tested live via `test_attack_simulation.py`: **ALL UNIT TESTS PASSED**)
- **Extraction & verification:** Reuses `src/extract_watermark.py::extract_watermark` and `src/verify_watermark.py::verify_watermark`
- **Verification threshold:** `NC >= 0.80` **AND** `BER <= 20.0%`
- **Attack-level denominator:** `n = 785` successfully embedded images (`526` embedding failures excluded from attack failure counts and tracked separately in `N = 1,311` overall rates)
- **Extraction failures among `n = 785`:** `0` across all `32` conditions
- **SHA-256 immutability:** Original MRI, watermarked MRI, masks, and `outputs/watermark/binary_watermark.npy` verified untouched

## 2. Six Attack Categories & 32 Conditions

| Attack Category | Parameter Convention | Levels | Alignment Modes | Condition Rows |
|---|---|---|---:|---:|
| No Attack (Baseline) | None (`0`) | 1 | `none` | 1 |
| Gaussian Noise | Variance on `[0, 1]` | `0.001, 0.005, 0.01, 0.02` | `direct` | 4 |
| Salt-and-Pepper Noise | Noise density | `0.01, 0.03, 0.05, 0.10` | `direct` | 4 |
| JPEG Compression | Quality Factor (QF) | `90, 70, 50, 30` | `direct` | 4 |
| Image Rotation | Degrees | `5°, 10°, 15°, 30°` | `direct` + `aligned` | 8 |
| Image Cropping | Border % cropped | `5%, 10%, 20%, 30%` | `direct` + `aligned` | 8 |
| Median Filtering | Kernel size | `3×3, 5×5, 7×7` | `direct` | 3 |
| **Total** | | | | **32** |

## 3. Key Verified Findings (`n = 785` Embedded / `N = 1,311` Total)

- **Baseline (No Attack):** `785/785` (`100.0%` embedded / `59.9%` overall), SSIM `0.9967`, PSNR `48.19 dB`, BER `0.03%`, NC `0.9997`.
- **Strong robustness:**
  - JPEG `QF=90`: `785/785` (`100.0%`), SSIM `0.9833`, BER `0.84%`, NC `0.9913`.
  - JPEG `QF=70`: `582/785` (`74.1%`), SSIM `0.9527`, BER `17.04%`, NC `0.8225`.
  - Salt-and-Pepper `d=0.01`: `785/785` (`100.0%`), SSIM `0.8212`, BER `7.44%`, NC `0.9233`.
  - Aligned Cropping `5%–20%`: `785/785` (`100.0%`), BER `0.30%–1.05%`, NC `0.9888–0.9969`.
  - Aligned Cropping `30%`: `770/785` (`98.1%`), BER `2.74%`, NC `0.9701`.
- **Limited / expected failure regimes:**
  - Gaussian Noise (`var >= 0.001`): `0/785` (`0.0%`), BER `42.98%–50.62%` (noise exceeds `±Δ/2 = ±6.0` parity-QIM decision margin).
  - Median Filtering (`3×3`+): `0/785` (`0.0%`), BER `37.82%–49.12%` (spatial smoothing destroys high-frequency DCT parity).
  - JPEG `QF <= 50`: `0/785` (`0.0%`), BER `31.04%–43.00%`.
  - Direct Rotation & Direct Cropping: `0/785` (`0.0%`), BER `47.33%–49.86%` (pure block-grid desynchronization).
  - Aligned Rotation (`5°–30°`): `96–125 / 785` (`12.2%–15.9%`), BER `25.25%–26.58%` (interpolation distortion degrades AC parity).

All 32 condition rows are recorded in full in `outputs/final_audit/attack_validation_summary.csv`.
