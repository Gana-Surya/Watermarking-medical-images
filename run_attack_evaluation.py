"""Dataset-Level Robustness Evaluation Across All Held-Out Testing MRIs.

Executes the exact existing pipeline (BrainTumorCNN + Grad-CAM + brain_mask +
ROI generation + DWT-DCT-QIM embedding) across all 1,311 images in
`data/processed_mri/Testing/`, then evaluates every successfully watermarked
image against all 6 attacks x all configured severities (plus no-attack baseline,
and both direct and aligned extraction for Rotation & Cropping).

Failed embedding images are explicitly logged in the detailed CSV and
preserved in the evaluation denominator (total_dataset_images = 1,311).
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import torch

from attack_simulation import (
    ATTACK_PARAMS,
    DEFAULT_BER_THRESHOLD_PCT,
    DEFAULT_NC_THRESHOLD,
    DEFAULT_SEED,
    evaluate_all_attacks_on_image,
    format_param,
    results_to_dataframe,
    summarize_attack_results,
)
from src.brain_mask import process_brain_mask
from src.embed_watermark import embed_watermark
from src.gradcam import BrainTumorCNN, GradCAM
from src.roi_generation import generate_roi_mask

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed_mri" / "Testing"
MODEL_PATH = PROJECT_DIR / "models" / "brain_mri_cnn.pth"
OUT_DIR = PROJECT_DIR / "outputs" / "attack_evaluation"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMAGE_SIZE = 224
WATERMARK_SIZE = (32, 32)
DEVICE = torch.device("cpu")
torch.set_num_threads(4)


def load_cnn_model() -> BrainTumorCNN:
    model = BrainTumorCNN(num_classes=len(CLASSES))
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def build_reference_watermark() -> np.ndarray:
    rng = np.random.default_rng(DEFAULT_SEED)
    return rng.integers(0, 2, size=WATERMARK_SIZE, dtype=np.uint8)


def get_expected_conditions() -> List[tuple]:
    conds = [("No Attack (Baseline)", 0, format_param("No Attack (Baseline)", 0), "none")]
    for atk, params in ATTACK_PARAMS.items():
        for p in params:
            conds.append((atk, p, format_param(atk, p), "direct"))
            if atk in {"Image Rotation", "Image Cropping"}:
                conds.append((atk, p, format_param(atk, p), "aligned"))
    return conds


def run_gradcam(model: BrainTumorCNN, image_uint8: np.ndarray) -> tuple:
    tensor = torch.from_numpy(image_uint8.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))

    target_layer = model.features[12]
    cam = GradCAM(model, target_layer)
    try:
        heatmap, _, _ = cam.generate(tensor, target_class=pred_idx)
    finally:
        cam.remove_hooks()

    heatmap = cv2.resize(heatmap.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE))
    heatmap = np.clip(heatmap, 0.0, 1.0)
    return CLASSES[pred_idx], float(probs[pred_idx] * 100.0), heatmap


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== DATASET-LEVEL ATTACK ROBUSTNESS EVALUATION ==========")
    print(f"Dataset dir : {DATA_DIR}")
    print(f"Model path  : {MODEL_PATH}")
    print(f"Output dir  : {OUT_DIR}")
    print(f"NC threshold: >= {DEFAULT_NC_THRESHOLD:.2f} | BER threshold: <= {DEFAULT_BER_THRESHOLD_PCT:.1f}%")

    model = load_cnn_model()
    watermark = build_reference_watermark()

    # Cross-verify watermark against saved binary_watermark.npy
    saved_wm_path = PROJECT_DIR / "outputs" / "watermark" / "binary_watermark.npy"
    wm_matches_saved = False
    if saved_wm_path.exists():
        saved_wm = np.load(saved_wm_path)
        wm_matches_saved = bool(np.array_equal(watermark, saved_wm))
    print(f"Reference watermark matches outputs/watermark/binary_watermark.npy: {wm_matches_saved}")

    # Collect all test images
    image_items: List[tuple] = []
    for cls in CLASSES:
        cls_dir = DATA_DIR / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        for p in sorted(cls_dir.glob("*.png")):
            image_items.append((cls, p))

    total_images = len(image_items)
    expected_conds = get_expected_conditions()
    print(f"Total test images: {total_images}")
    print(f"Conditions per image: {len(expected_conds)} (1 baseline + 31 attack/alignment conditions)")

    detailed_rows: List[Dict[str, Any]] = []
    embedding_status_counts: Dict[str, int] = {}
    class_embed_counts: Dict[str, Dict[str, int]] = {c: {"total": 0, "ok": 0, "fail": 0} for c in CLASSES}
    sample_visual_saved = False

    for idx, (cls_name, img_path) in enumerate(image_items, start=1):
        img_id = img_path.stem
        class_embed_counts[cls_name]["total"] += 1

        orig = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if orig is None:
            status = "FAILED_IMAGE_LOAD"
            err_msg = f"Cannot load {img_path}"
            embedding_status_counts[status] = embedding_status_counts.get(status, 0) + 1
            class_embed_counts[cls_name]["fail"] += 1
            for atk, param, plabel, amode in expected_conds:
                detailed_rows.append({
                    "image_id": img_id,
                    "class": cls_name,
                    "cnn_pred_class": "",
                    "embedding_status": status,
                    "attack_type": atk,
                    "parameter": param,
                    "parameter_label": plabel,
                    "alignment_mode": amode,
                    "mse_orig_vs_attacked": np.nan,
                    "psnr_orig_vs_attacked_db": np.nan,
                    "ssim_orig_vs_attacked": np.nan,
                    "nc": np.nan,
                    "ber_percent": np.nan,
                    "ber_fraction": np.nan,
                    "bit_accuracy_percent": np.nan,
                    "total_bits": int(watermark.size),
                    "matching_bits": np.nan,
                    "incorrect_bits": np.nan,
                    "exact_recovery": False,
                    "verification_passed": False,
                    "verification_status": "EMBEDDING_FAILED",
                    "extraction_status": "NOT_ATTEMPTED",
                    "error_message": err_msg,
                })
            continue

        orig = cv2.resize(orig, (IMAGE_SIZE, IMAGE_SIZE))
        pred_cls, pred_conf, heatmap = run_gradcam(model, orig)

        emb_status = "OK"
        emb_err = ""
        roi_mask = None
        brain_mask = None
        wm_img = None

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                brain_res = process_brain_mask(image_input=orig, image_name=img_id, save=False)
                brain_mask = brain_res["brain_mask"]
        except Exception as exc:
            emb_status = "FAILED_BRAIN_MASK"
            emb_err = str(exc)

        if emb_status == "OK":
            try:
                # Match existing app.py pipeline faithfully (brain_mask=None fallback in generate_roi_mask)
                with contextlib.redirect_stdout(io.StringIO()):
                    roi_mask, _thr, _roi_ratio = generate_roi_mask(heatmap, orig)
                if roi_mask is None:
                    emb_status = "FAILED_ROI_NONE"
                    emb_err = "ROI mask generation returned None"
                else:
                    roi_mask = (roi_mask > 0).astype(np.uint8)
            except Exception as exc:
                emb_status = "FAILED_ROI_ERROR"
                emb_err = str(exc)

        if emb_status == "OK":
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    emb_res = embed_watermark(
                        mri=orig.copy(),
                        roi=roi_mask.copy(),
                        brain=brain_mask.copy(),
                        watermark=watermark.copy(),
                        output_path=None,
                    )
                wm_img = emb_res["watermarked_image"]
            except RuntimeError as exc:
                if "capacity" in str(exc).lower():
                    emb_status = "FAILED_CAPACITY"
                else:
                    emb_status = "FAILED_EMBEDDING"
                emb_err = str(exc)
            except Exception as exc:
                emb_status = "FAILED_EMBEDDING"
                emb_err = str(exc)

        embedding_status_counts[emb_status] = embedding_status_counts.get(emb_status, 0) + 1

        if emb_status != "OK":
            class_embed_counts[cls_name]["fail"] += 1
            for atk, param, plabel, amode in expected_conds:
                detailed_rows.append({
                    "image_id": img_id,
                    "class": cls_name,
                    "cnn_pred_class": pred_cls,
                    "embedding_status": emb_status,
                    "attack_type": atk,
                    "parameter": param,
                    "parameter_label": plabel,
                    "alignment_mode": amode,
                    "mse_orig_vs_attacked": np.nan,
                    "psnr_orig_vs_attacked_db": np.nan,
                    "ssim_orig_vs_attacked": np.nan,
                    "nc": np.nan,
                    "ber_percent": np.nan,
                    "ber_fraction": np.nan,
                    "bit_accuracy_percent": np.nan,
                    "total_bits": int(watermark.size),
                    "matching_bits": np.nan,
                    "incorrect_bits": np.nan,
                    "exact_recovery": False,
                    "verification_passed": False,
                    "verification_status": "EMBEDDING_FAILED",
                    "extraction_status": "NOT_ATTEMPTED",
                    "error_message": emb_err,
                })
        else:
            class_embed_counts[cls_name]["ok"] += 1
            # Save sample visual bundle for Te-gl_0067 (or first valid glioma image)
            if not sample_visual_saved and img_id == "Te-gl_0067":
                sample_dir = OUT_DIR / "sample_visuals_Te-gl_0067"
                sample_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(sample_dir / "original_mri.png"), orig)
                cv2.imwrite(str(sample_dir / "watermarked_mri.png"), wm_img)
                cv2.imwrite(str(sample_dir / "original_watermark.png"), watermark * 255)
                np.save(sample_dir / "roi_mask.npy", roi_mask)
                cv2.imwrite(str(sample_dir / "brain_mask.png"), brain_mask)
                sample_visual_saved = True

            # Evaluate all attacks independently
            eval_list = evaluate_all_attacks_on_image(
                original_mri=orig,
                watermarked_mri=wm_img,
                roi_mask=roi_mask,
                brain_mask=brain_mask,
                original_watermark=watermark,
                include_baseline=True,
                include_aligned=True,
                seed=DEFAULT_SEED,
                nc_threshold=DEFAULT_NC_THRESHOLD,
                ber_threshold_pct=DEFAULT_BER_THRESHOLD_PCT,
            )
            for rec in eval_list:
                rec_out = {
                    "image_id": img_id,
                    "class": cls_name,
                    "cnn_pred_class": pred_cls,
                    "embedding_status": emb_status,
                }
                for k, v in rec.items():
                    if k in {"attacked_image", "extracted_watermark"}:
                        continue
                    rec_out[k] = v
                detailed_rows.append(rec_out)

        if idx % 100 == 0 or idx == total_images:
            elapsed = time.perf_counter() - t0
            print(
                f"Progress: {idx}/{total_images} images | "
                f"OK={embedding_status_counts.get('OK', 0)} | "
                f"Elapsed={elapsed:.1f}s",
                flush=True,
            )

    # Save detailed CSV
    detailed_df = pd.DataFrame(detailed_rows)
    detailed_csv = OUT_DIR / "attack_results_detailed.csv"
    detailed_df.to_csv(detailed_csv, index=False)

    # Save summary CSV (keeping failed embeddings and failed extractions explicitly visible)
    summary_df = summarize_attack_results(detailed_df, total_dataset_images=total_images)
    summary_csv = OUT_DIR / "attack_results_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Save class-wise breakdown CSV for representative/all attacks
    class_rows = []
    for (cls_name, atk, param, plabel, amode), grp in detailed_df.groupby(
        ["class", "attack_type", "parameter", "parameter_label", "alignment_mode"], sort=False
    ):
        emb_ok = grp[grp["embedding_status"] == "OK"]
        ext_ok = emb_ok[emb_ok["extraction_status"] == "OK"]
        class_rows.append({
            "class": cls_name,
            "attack_type": atk,
            "parameter": param,
            "parameter_label": plabel,
            "alignment_mode": amode,
            "total_images": int(len(grp)),
            "embedded_images": int(len(emb_ok)),
            "embedding_failed": int(len(grp) - len(emb_ok)),
            "successful_extractions": int(len(ext_ok)),
            "verification_passed_count": int(ext_ok["verification_passed"].astype(bool).sum()) if len(ext_ok) else 0,
            "mean_ssim": float(pd.to_numeric(emb_ok["ssim_orig_vs_attacked"], errors="coerce").mean()) if len(emb_ok) else np.nan,
            "mean_ber_percent": float(pd.to_numeric(ext_ok["ber_percent"], errors="coerce").mean()) if len(ext_ok) else np.nan,
            "mean_nc": float(pd.to_numeric(ext_ok["nc"], errors="coerce").mean()) if len(ext_ok) else np.nan,
        })
    class_csv = OUT_DIR / "attack_results_by_class.csv"
    pd.DataFrame(class_rows).to_csv(class_csv, index=False)

    elapsed_total = time.perf_counter() - t0
    meta = {
        "total_dataset_images": total_images,
        "embedding_status_counts": embedding_status_counts,
        "class_embed_counts": class_embed_counts,
        "watermark_matches_saved_npy": wm_matches_saved,
        "pipeline_mode": "original_app_pipeline (brain_mask=None in generate_roi_mask)",
        "nc_threshold": DEFAULT_NC_THRESHOLD,
        "ber_threshold_pct": DEFAULT_BER_THRESHOLD_PCT,
        "random_seed": DEFAULT_SEED,
        "attack_params": ATTACK_PARAMS,
        "runtime_seconds": elapsed_total,
        "detailed_rows": int(len(detailed_df)),
        "summary_rows": int(len(summary_df)),
    }
    meta_path = OUT_DIR / "attack_evaluation_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Sync key outputs to research_paper/
    rp_res = PROJECT_DIR / "research_paper" / "results"
    rp_tab = PROJECT_DIR / "research_paper" / "tables"
    rp_res.mkdir(parents=True, exist_ok=True)
    rp_tab.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(rp_tab / "attack_results.csv", index=False)
    summary_df.to_csv(rp_res / "attack_results_summary.csv", index=False)
    (rp_res / "attack_evaluation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n========== EVALUATION COMPLETE ==========")
    print(f"Total runtime : {elapsed_total:.1f}s")
    print(f"Status counts : {embedding_status_counts}")
    print(f"Detailed CSV  : {detailed_csv} ({len(detailed_df)} rows)")
    print(f"Summary CSV   : {summary_csv} ({len(summary_df)} rows)")
    print(f"Class CSV     : {class_csv}")
    print(f"Metadata JSON : {meta_path}")
    print("\n--- SUMMARY TABLE ---")
    disp_cols = [
        "attack_type", "parameter_label", "alignment_mode",
        "evaluated_images", "verification_passed_count",
        "verification_success_rate_among_embedded_pct",
        "mean_ssim", "mean_ber_percent", "mean_nc",
    ]
    print(summary_df[disp_cols].to_string(index=False))


if __name__ == "__main__":
    main()
