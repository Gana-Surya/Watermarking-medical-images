
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed_mri" / "Testing"

MODEL_PATH = PROJECT_DIR / "models" / "brain_mri_cnn.pth"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "gradcam"

HEATMAP_DIR = OUTPUT_DIR / "heatmaps"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_SIZE = 224

DEVICE = torch.device("cpu")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(4)


# ==========================================
# 2. CNN ARCHITECTURE
# ==========================================

class BrainTumorCNN(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


# ==========================================
# 3. GRAD-CAM CLASS
# ==========================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model

        self.activations = None
        self.gradients = None

        self.target_layer = target_layer

        self.hook = target_layer.register_forward_hook(
            self.save_activation
        )

    def save_activation(self, module, inputs, output):

        self.activations = output

        output.register_hook(
            self.save_gradient
        )

    def save_gradient(self, gradient):

        self.gradients = gradient

    def generate(self, image_tensor, target_class=None):

        self.model.zero_grad(set_to_none=True)

        output = self.model(image_tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        predicted_class = output.argmax(
            dim=1
        ).item()

        if target_class is None:
            target_class = predicted_class

        score = output[:, target_class]

        score.backward()

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * self.activations
        ).sum(dim=1)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = cam - cam.min()

        cam = cam / (cam.max() + 1e-8)

        return (
            cam,
            predicted_class,
            probabilities.detach().cpu().numpy()[0]
        )

    def remove_hooks(self):

        self.hook.remove()


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = BrainTumorCNN(num_classes=4)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("CNN model loaded successfully.")

    return model


# ==========================================
# 5. PREPARE MRI IMAGE
# ==========================================

def prepare_image(image_input):

    """
    Accepts:
        - Image file path
        - PIL Image
        - NumPy image array

    Returns:
        Original grayscale MRI
        Normalized PyTorch tensor
    """

    if isinstance(image_input, (str, Path)):

        with Image.open(image_input) as img:

            image = img.convert("L")

    elif isinstance(image_input, Image.Image):

        image = image_input.convert("L")

    elif isinstance(image_input, np.ndarray):

        array = image_input

        if array.ndim == 3:

            if array.shape[2] == 4:

                array = cv2.cvtColor(
                    array.astype(np.uint8),
                    cv2.COLOR_RGBA2GRAY
                )

            else:

                array = cv2.cvtColor(
                    array.astype(np.uint8),
                    cv2.COLOR_RGB2GRAY
                )

        if array.ndim != 2:

            raise ValueError(
                "Invalid MRI image dimensions."
            )

        image = Image.fromarray(
            array.astype(np.uint8)
        )

    else:

        raise TypeError(
            "Unsupported MRI image input."
        )

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    original = np.array(
        image,
        dtype=np.uint8
    )

    image_array = (
        original.astype(np.float32) / 255.0
    )

    image_tensor = torch.from_numpy(
        image_array
    ).unsqueeze(0).unsqueeze(0)

    return original, image_tensor


# ==========================================
# 6. CREATE GRAD-CAM OVERLAY
# ==========================================

def create_gradcam_overlay(original, heatmap):

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    original_rgb = cv2.cvtColor(
        original,
        cv2.COLOR_GRAY2RGB
    )

    overlay = cv2.addWeighted(
        original_rgb,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return overlay


# ==========================================
# 7. GENERATE GRAD-CAM
# ==========================================

def generate_gradcam(
    model,
    image_input,
    target_class=None,
    save=True,
    image_name=None
):

    """
    Streamlit-compatible Grad-CAM generation.

    Returns:
        original
        heatmap
        overlay
        predicted_class
        predicted_label
        confidence
        probabilities
        image_tensor
    """

    original, image_tensor = prepare_image(
        image_input
    )

    image_tensor = image_tensor.to(DEVICE)

    # Last convolutional layer
    target_layer = model.features[12]

    gradcam = GradCAM(
        model,
        target_layer
    )

    try:

        heatmap, predicted_class, probabilities = (
            gradcam.generate(
                image_tensor,
                target_class
            )
        )

    finally:

        gradcam.remove_hooks()

    predicted_label = CLASSES[predicted_class]

    confidence = float(
        probabilities[predicted_class] * 100
    )

    overlay = create_gradcam_overlay(
        original,
        heatmap
    )

    # ======================================
    # SAVE HEATMAP
    # ======================================

    heatmap_path = None

    if save:

        HEATMAP_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        if image_name:

            stem = Path(image_name).stem

        elif isinstance(image_input, (str, Path)):

            stem = Path(image_input).stem

        else:

            stem = "uploaded_mri"

        heatmap_path = (
            HEATMAP_DIR / f"{stem}.npy"
        )

        np.save(
            heatmap_path,
            np.asarray(heatmap, dtype=np.float32)
        )

    # ======================================
    # SAVE VISUALIZATION
    # ======================================

    visualization_path = None

    if save:

        if image_name:

            stem = Path(image_name).stem

        elif isinstance(image_input, (str, Path)):

            stem = Path(image_input).stem

        else:

            stem = "uploaded_mri"

        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 5)
        )

        axes[0].imshow(
            original,
            cmap="gray"
        )
        axes[0].set_title("Original MRI")

        axes[1].imshow(
            heatmap,
            cmap="jet"
        )
        axes[1].set_title("Grad-CAM Heatmap")

        axes[2].imshow(overlay)
        axes[2].set_title("Grad-CAM Overlay")

        for ax in axes:
            ax.axis("off")

        plt.suptitle(
            f"Prediction: {predicted_label} | "
            f"Confidence: {confidence:.2f}%"
        )

        plt.tight_layout()

        visualization_path = (
            OUTPUT_DIR / f"{stem}_gradcam.png"
        )

        plt.savefig(
            visualization_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

    return {

        "original": original,

        "heatmap": heatmap,

        "overlay": overlay,

        "predicted_class": predicted_class,

        "predicted_label": predicted_label,

        "confidence": confidence,

        "probabilities": probabilities,

        "image_tensor": image_tensor,

        "heatmap_path": (
            str(heatmap_path)
            if heatmap_path else None
        ),

        "visualization_path": (
            str(visualization_path)
            if visualization_path else None
        )
    }


# ==========================================
# 8. FULL TEST DATASET EVALUATION
# ==========================================

def evaluate_full_test_set(model):

    print(
        "\n========== FULL TEST DATASET EVALUATION =========="
    )

    y_true = []
    y_pred = []

    for class_index, class_name in enumerate(CLASSES):

        class_folder = DATA_DIR / class_name

        if not class_folder.exists():
            continue

        images = sorted(
            class_folder.glob("*.png")
        )

        print(
            f"Evaluating {class_name}: {len(images)} images"
        )

        for image_path in images:

            _, image_tensor = prepare_image(
                image_path
            )

            image_tensor = image_tensor.to(DEVICE)

            with torch.no_grad():

                output = model(image_tensor)

                prediction = output.argmax(
                    dim=1
                ).item()

            y_true.append(class_index)
            y_pred.append(prediction)

    if not y_true:

        raise RuntimeError(
            "No test images found."
        )

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES)))
    )

    print("\n========== CONFUSION MATRIX ==========")

    print(cm)

    accuracy = np.mean(
        np.array(y_true) == np.array(y_pred)
    )

    print(
        f"\nOverall Test Accuracy: {accuracy * 100:.2f}%"
    )

    return cm


# ==========================================
# 9. GENERATE GRAD-CAM DATASET RESULTS
# ==========================================

def main():

    model = load_model()

    evaluate_full_test_set(model)

    print("\n========== GRAD-CAM VALIDATION ==========")

    rng = random.Random(42)

    for class_name in CLASSES:

        class_folder = DATA_DIR / class_name

        images = sorted(
            class_folder.glob("*.png")
        )

        print(f"\nClass: {class_name}")

        if not images:

            print("No images found.")

            continue

        selected_images = rng.sample(
            images,
            min(5, len(images))
        )

        for image_path in selected_images:

            results = generate_gradcam(
                model,
                image_path,
                save=True
            )

            print("\nImage:", image_path.name)

            print(
                "Predicted class:",
                results["predicted_label"]
            )

            print(
                f"Confidence: {results['confidence']:.2f}%"
            )

            print(
                "Saved:",
                results["visualization_path"]
            )

    print("\nGrad-CAM validation completed!")


if __name__ == "__main__":

    main()
