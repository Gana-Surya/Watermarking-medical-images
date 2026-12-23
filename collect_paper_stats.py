"""Collect live verified dataset, CNN, leakage, environment, and overview figures."""

from __future__ import annotations

import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import scipy
import skimage
import sklearn
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.gradcam import BrainTumorCNN

ROOT = Path(__file__).resolve().parent
PAPER_DIR = ROOT / "research_paper"
RES_DIR = PAPER_DIR / "results"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMAGE_SIZE = 224
DEVICE = torch.device("cpu")
torch.set_num_threads(4)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def audit_dataset_dir(base_dir: Path, label: str, exts: set[str]):
    counts = {}
    hash_map = defaultdict(list)
    total_train = 0
    total_test = 0
    for split in ["Training", "Testing"]:
        counts[split] = {}
        for cls in CLASSES:
            folder = base_dir / split / cls
            files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)
            counts[split][cls] = len(files)
            if split == "Training":
                total_train += len(files)
            else:
                total_test += len(files)
            for p in files:
                hash_map[_md5(p)].append((split, cls, str(p.relative_to(base_dir))))
    cross_split_groups = 0
    cross_class_groups = 0
    test_dup_paths = set()
    for items in hash_map.values():
        splits = {x[0] for x in items}
        classes = {x[1] for x in items}
        if len(splits) > 1:
            cross_split_groups += 1
            for sp, cls, rel in items:
                if sp == "Testing":
                    test_dup_paths.add(rel.replace("\\", "/"))
        if len(classes) > 1:
            cross_class_groups += 1
    return {
        "label": label,
        "counts": counts,
        "total_train": total_train,
        "total_test": total_test,
        "total": total_train + total_test,
        "cross_split_duplicate_groups": cross_split_groups,
        "cross_class_duplicate_groups": cross_class_groups,
    }, test_dup_paths


def eval_paths(model, paths, labels, split_name):
    y_true = []
    y_pred = []
    model.eval()
    with torch.no_grad():
        for p, y in zip(paths, labels):
            with Image.open(p) as img:
                arr = np.array(img.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(DEVICE)
            pred = int(model(t).argmax(dim=1).item())
            y_true.append(int(y))
            y_pred.append(pred)
    rep = classification_report(y_true, y_pred, labels=list(range(len(CLASSES))), target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    return {
        "split": split_name,
        "num_images": len(y_true),
        "correct": int(np.sum(np.array(y_true) == np.array(y_pred))),
        "accuracy": acc,
        "macro_precision": float(rep["macro avg"]["precision"]),
        "macro_recall": float(rep["macro avg"]["recall"]),
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "weighted_f1": float(rep["weighted avg"]["f1-score"]),
        "confusion_matrix": cm,
        "classification_report": rep,
    }, y_true, y_pred


def draw_architecture_figure():
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        (0.2, 2.35, 1.35, 1.0, "Input MRI\n(224×224\nGrayscale)", "#D6EAF8", "#1B4F72"),
        (1.85, 2.35, 1.45, 1.0, "BrainTumorCNN\n(4 Conv Blocks,\n98,148 params)", "#D5F5E3", "#145A32"),
        (3.6, 2.35, 1.35, 1.0, "Grad-CAM\n(features[12])\nSaliency Map", "#FCF3CF", "#7D6608"),
        (5.25, 2.35, 1.45, 1.0, "Protected ROI\n(40th pct +\n11×11 Dilate)", "#FADBD8", "#78281F"),
        (7.0, 2.35, 1.55, 1.0, "4×4 Haar DWT\n+ DCT + QIM\n(Δ = 12.0, 1024b)", "#E8DAEF", "#4A235A"),
        (8.85, 2.35, 1.45, 1.0, "Watermarked\nMRI (uint8)\nROI Unchanged", "#D6EAF8", "#1B4F72"),
        (1.85, 0.55, 1.45, 1.0, "Otsu Head\nMask\n(≥80% cov.)", "#EBDEF0", "#512E5F"),
        (4.1, 0.55, 2.35, 1.0, "attack_simulation.py\n6 Independent Attacks\n(Direct + Aligned Geo.)", "#FDEBD0", "#7E5109"),
        (7.0, 0.55, 1.55, 1.0, "Semi-Blind\nExtractor\n(roi + brain mask)", "#E8DAEF", "#4A235A"),
        (8.85, 0.55, 1.45, 1.0, "Metrics & Verify\nSSIM, PSNR,\nBER%, NC", "#D1F2EB", "#0E6251"),
    ]
    for x, y, w, h, text, fc, ec in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111")

    arrows = [
        ((1.55, 2.85), (1.85, 2.85)),
        ((3.3, 2.85), (3.6, 2.85)),
        ((4.95, 2.85), (5.25, 2.85)),
        ((6.7, 2.85), (7.0, 2.85)),
        ((8.55, 2.85), (8.85, 2.85)),
        ((0.87, 2.35), (1.85, 1.05)),
        ((3.3, 1.05), (4.1, 1.05)),
        ((9.57, 2.35), (5.27, 1.55)),
        ((6.45, 1.05), (7.0, 1.05)),
        ((8.55, 1.05), (8.85, 1.05)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=1.35))

    ax.set_title("System Architecture: Explainable MRI Watermarking & Attack Evaluation Pipeline", fontsize=11.5, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "system_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_cnn_figure():
    fig, ax = plt.subplots(figsize=(10.5, 2.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    stages = [
        ("Input\n1×224×224", "#EAF2F8"),
        ("Block 1\nConv 1→16\nBN+ReLU+Pool\n16×112×112", "#D4E6F1"),
        ("Block 2\nConv 16→32\nBN+ReLU+Pool\n32×56×56", "#A9CCE3"),
        ("Block 3\nConv 32→64\nBN+ReLU+Pool\n64×28×28", "#7FB3D5"),
        ("Block 4\nConv 64→128\nBN+ReLU+Pool\n128×14×14", "#5499C7"),
        ("GAP\n128×1×1", "#D5F5E3"),
        ("Dropout(0.3)\nLinear(128→4)\n4 Classes", "#FCF3CF"),
    ]
    x = 0.25
    w = 1.25
    for i, (lbl, col) in enumerate(stages):
        rect = mpatches.FancyBboxPatch((x, 0.75), w, 1.35, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor=col, edgecolor="#1B4F72", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, 1.42, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111")
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + 0.2, 1.42), xytext=(x + w, 1.42), arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.4))
        if i == 4:
            ax.annotate("Grad-CAM Hook\n(features[12])", xy=(x + w / 2, 0.75), xytext=(x + w / 2, 0.18), ha="center", fontsize=7.2, fontweight="bold", color="#922B21", arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.2))
        x += w + 0.2
    ax.set_title("BrainTumorCNN Architecture (98,148 Trainable Parameters)", fontsize=11, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cnn_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_dataset_fig(raw_ds):
    tr = [raw_ds["counts"]["Training"][c] for c in CLASSES]
    te = [raw_ds["counts"]["Testing"][c] for c in CLASSES]
    x = np.arange(len(CLASSES))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    b1 = ax.bar(x - w / 2, tr, width=w, color="#1F77B4", label="Training (n = 5,712)")
    b2 = ax.bar(x + w / 2, te, width=w, color="#E67E22", label="Testing (n = 1,311)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 22, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CLASSES])
    ax.set_ylabel("Number of Images")
    ax.set_title("Brain Tumor MRI Dataset Distribution (Total N = 7,023)")
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dataset_distribution.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_cm_fig(val_res, tst_res):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, res, title in [
        (axes[0], val_res, f"Validation Split (n={val_res['num_images']}, Acc={val_res['accuracy']*100:.2f}%)"),
        (axes[1], tst_res, f"Held-Out Test Split (n={tst_res['num_images']}, Acc={tst_res['accuracy']*100:.2f}%)"),
    ]:
        cm = np.array(res["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels([c.capitalize() for c in CLASSES], rotation=20, ha="right", fontsize=8)
        ax.set_yticklabels([c.capitalize() for c in CLASSES], fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        thresh = cm.max() / 2.0
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "classification_performance.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("Auditing raw & processed datasets...")
    raw_ds, _ = audit_dataset_dir(ROOT / "data" / "brain_mri", "RAW", {".jpg", ".jpeg", ".png"})
    proc_ds, proc_test_dup_rels = audit_dataset_dir(ROOT / "data" / "processed_mri", "PROCESSED", {".png"})
    (RES_DIR / "dataset_audit.json").write_text(json.dumps({"raw": raw_ds, "processed": proc_ds}, indent=2), encoding="utf-8")

    print("Evaluating BrainTumorCNN checkpoint...")
    ckpt = torch.load(ROOT / "models" / "brain_mri_cnn.pth", map_location=DEVICE, weights_only=True)
    model = BrainTumorCNN(num_classes=4)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Reproduce exact 80/20 stratified validation split from src/classifier.py
    tr_paths, tr_labels = [], []
    for ci, cls in enumerate(CLASSES):
        for p in sorted((ROOT / "data" / "processed_mri" / "Training" / cls).glob("*.png")):
            tr_paths.append(p)
            tr_labels.append(ci)
    _, val_paths, _, val_labels = train_test_split(tr_paths, tr_labels, test_size=0.20, random_state=42, stratify=tr_labels)
    val_res, _, _ = eval_paths(model, val_paths, val_labels, "Validation_Split")

    te_paths, te_labels, te_rels = [], [], []
    base_te = ROOT / "data" / "processed_mri"
    for ci, cls in enumerate(CLASSES):
        for p in sorted((base_te / "Testing" / cls).glob("*.png")):
            te_paths.append(p)
            te_labels.append(ci)
            te_rels.append(str(p.relative_to(base_te)).replace("\\", "/"))
    tst_res, yt, yp = eval_paths(model, te_paths, te_labels, "Held_Out_Testing")

    dup_mask = np.array([rel in proc_test_dup_rels for rel in te_rels])
    yt_a, yp_a = np.array(yt), np.array(yp)
    leak = {
        "dup_test_n": int(dup_mask.sum()),
        "dedup_test_n": int((~dup_mask).sum()),
        "dup_test_acc": float(np.mean(yt_a[dup_mask] == yp_a[dup_mask])) if dup_mask.any() else 0.0,
        "dedup_test_acc": float(np.mean(yt_a[~dup_mask] == yp_a[~dup_mask])) if (~dup_mask).any() else 0.0,
    }
    (RES_DIR / "data_leakage_impact.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")

    cnn_summary = {
        "checkpoint_metadata": {
            "path": "models/brain_mri_cnn.pth",
            "trainable_params": trainable,
            "best_val_accuracy": float(ckpt.get("best_val_accuracy", val_res["accuracy"])),
        },
        "validation_split": val_res,
        "held_out_testing": tst_res,
    }
    (RES_DIR / "cnn_verification_summary.json").write_text(json.dumps(cnn_summary, indent=2), encoding="utf-8")

    env = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "pywavelets": pywt.__version__,
        "scipy": scipy.__version__,
        "skimage": skimage.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (RES_DIR / "environment_info.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    # Minimal compatible overall_metrics_summary & existing_runs_reverification CSV
    atk_df = pd.read_csv(ROOT / "outputs" / "attack_evaluation" / "attack_results_summary.csv")
    base_row = atk_df[atk_df["attack_type"] == "No Attack (Baseline)"].iloc[0]
    (RES_DIR / "overall_metrics_summary.json").write_text(json.dumps({
        "original_app_pipeline": {
            "metrics": {
                "SSIM": {"mean": float(base_row["mean_ssim"])},
                "PSNR_dB": {"mean": float(base_row["mean_psnr_db"])},
                "BER_percent": {"mean": float(base_row["mean_ber_percent"])},
                "NC": {"mean": float(base_row["mean_nc"])},
            }
        }
    }, indent=2), encoding="utf-8")

    ex_runs = []
    base_csv = ROOT / "outputs" / "evaluation" / "baseline_evaluation.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv).iloc[0]
        ex_runs.append({"image_id": "Te-gl_0067", "source": "baseline_evaluation.csv", "ssim": float(bdf["SSIM"]), "ber_pct": float(bdf["Bit_Error_Rate_Percent"]), "nc": float(bdf["NC"])})
    for rdir in sorted((ROOT / "outputs" / "streamlit_runs").iterdir()):
        ecsv = rdir / "evaluation.csv"
        if rdir.is_dir() and ecsv.exists():
            rdf = pd.read_csv(ecsv).iloc[0]
            ex_runs.append({"image_id": rdir.name, "source": "streamlit_runs", "ssim": float(rdf["SSIM"]), "ber_pct": float(rdf["BER"]), "nc": float(rdf["NC"])})
    pd.DataFrame(ex_runs).to_csv(RES_DIR / "existing_runs_reverification.csv", index=False)

    print("Generating fresh 300-DPI overview figures...")
    draw_architecture_figure()
    draw_cnn_figure()
    draw_dataset_fig(raw_ds)
    draw_cm_fig(val_res, tst_res)
    print(f"Done! Val Acc={val_res['accuracy']*100:.2f}%, Test Acc={tst_res['accuracy']*100:.2f}%, Dedup Test Acc={leak['dedup_test_acc']*100:.2f}% ({len(ex_runs)} existing runs indexed)")


if __name__ == "__main__":
    main()
