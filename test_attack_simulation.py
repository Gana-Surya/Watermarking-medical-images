"""Comprehensive unit & integration tests for attack_simulation.py."""

import hashlib
from pathlib import Path
import cv2
import numpy as np

from attack_simulation import (
    ATTACK_PARAMS,
    apply_attack,
    apply_cropping,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_median_filtering,
    apply_rotation,
    apply_salt_and_pepper_noise,
    evaluate_all_attacks_on_image,
    results_to_dataframe,
    summarize_attack_results,
)

BASE_DIR = Path(__file__).resolve().parent


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    orig_path = BASE_DIR / "data" / "processed_mri" / "Testing" / "glioma" / "Te-gl_0067.png"
    wm_img_path = BASE_DIR / "outputs" / "watermarked" / "Te-gl_0067_watermarked.png"
    roi_path = BASE_DIR / "outputs" / "roi_masks" / "Te-gl_0067_roi.npy"
    brain_path = BASE_DIR / "outputs" / "brain_masks" / "Te-gl_0067.png"
    wm_path = BASE_DIR / "outputs" / "watermark" / "binary_watermark.npy"

    orig = cv2.imread(str(orig_path), cv2.IMREAD_GRAYSCALE)
    wm_img = cv2.imread(str(wm_img_path), cv2.IMREAD_GRAYSCALE)
    roi = np.load(roi_path)
    brain = cv2.imread(str(brain_path), cv2.IMREAD_GRAYSCALE)
    wm = np.load(wm_path)

    assert orig is not None and wm_img is not None and brain is not None

    # Record file & array checksums BEFORE attacks
    file_hashes_before = {p: _sha256_file(p) for p in [orig_path, wm_img_path, roi_path, brain_path, wm_path]}
    arr_hashes_before = {
        "orig": _sha256_array(orig),
        "wm_img": _sha256_array(wm_img),
        "roi": _sha256_array(roi),
        "brain": _sha256_array(brain),
        "wm": _sha256_array(wm),
    }

    # 1. Test invalid parameter handling
    for fn, kwargs in [
        (apply_gaussian_noise, {"variance": -0.01}),
        (apply_salt_and_pepper_noise, {"density": 1.5}),
        (apply_jpeg_compression, {"quality": 0}),
        (apply_jpeg_compression, {"quality": 101}),
        (apply_cropping, {"crop_percent": 100}),
        (apply_median_filtering, {"kernel_size": 4}),
        (apply_attack, {"attack_type": "Unknown", "param": 1}),
    ]:
        try:
            fn(wm_img, **kwargs)
            raise AssertionError(f"Expected ValueError for {fn.__name__}({kwargs})")
        except ValueError:
            pass
    print("[PASS] Invalid parameter validation")

    # 2. Test determinism and shape/dtype preservation for all 6 attacks
    for atk, params in ATTACK_PARAMS.items():
        for p in params:
            a1 = apply_attack(wm_img, atk, p, seed=42)
            a2 = apply_attack(wm_img, atk, p, seed=42)
            assert a1.shape == wm_img.shape, f"Shape mismatch for {atk} {p}"
            assert a1.dtype == np.uint8, f"Dtype mismatch for {atk} {p}"
            assert np.array_equal(a1, a2), f"Non-deterministic output for {atk} {p}"
            assert not np.array_equal(a1, wm_img), f"Attack {atk} {p} produced identical image!"
    print("[PASS] All 6 attacks x all severities preserve shape/uint8 and are deterministic")

    # 3. Test Salt-and-Pepper pixel ratio
    sp = apply_salt_and_pepper_noise(wm_img, density=0.10, seed=123)
    diff_ratio = np.mean(sp != wm_img)
    assert 0.08 <= diff_ratio <= 0.11, f"Unexpected S&P ratio: {diff_ratio}"
    print(f"[PASS] Salt-and-Pepper density check (changed ratio={diff_ratio:.4f})")

    # 4. Run full evaluation on Te-gl_0067
    results = evaluate_all_attacks_on_image(
        original_mri=orig,
        watermarked_mri=wm_img,
        roi_mask=roi,
        brain_mask=brain,
        original_watermark=wm,
        include_baseline=True,
        include_aligned=True,
    )
    df = results_to_dataframe(results)
    print(f"\nEvaluated {len(df)} conditions on Te-gl_0067:")
    cols = ["attack_type", "parameter_label", "alignment_mode", "ssim_orig_vs_attacked",
            "psnr_orig_vs_attacked_db", "ber_percent", "nc", "verification_status"]
    print(df[cols].to_string(index=False))

    # 5. Cross-verify baseline against outputs/evaluation/baseline_evaluation.csv
    base_row = df[df["attack_type"] == "No Attack (Baseline)"].iloc[0]
    assert abs(base_row["ssim_orig_vs_attacked"] - 0.9925062420097855) < 1e-6
    assert abs(base_row["ber_percent"] - 0.0) < 1e-9
    assert abs(base_row["nc"] - 1.0) < 1e-9
    assert base_row["verification_status"] == "VERIFIED"
    print("\n[PASS] Baseline matches outputs/evaluation/baseline_evaluation.csv (|diff| < 1e-6)")

    # 6. Verify summary function works and keeps denominator honest
    summary = summarize_attack_results(df, total_dataset_images=1)
    assert len(summary) == len(df)
    assert (summary["evaluated_images"] == 1).all()
    print("[PASS] summarize_attack_results preserves all conditions and denominators")

    # 7. Verify NO original arrays or files were mutated
    for k, h in arr_hashes_before.items():
        cur = {"orig": orig, "wm_img": wm_img, "roi": roi, "brain": brain, "wm": wm}[k]
        assert _sha256_array(cur) == h, f"Array {k} was mutated!"
    for p, h in file_hashes_before.items():
        assert _sha256_file(p) == h, f"File {p} was modified!"
    print("[PASS] Original MRI, watermarked MRI, masks, and watermark are untouched (SHA-256 verified)")

    print("\nALL UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
