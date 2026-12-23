
from pathlib import Path
import random
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed_mri" / "Training"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001
RANDOM_SEED = 42

DEVICE = torch.device("cpu")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Limit CPU threads initially
torch.set_num_threads(4)


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ==========================================
# 3. LOAD DATASET PATHS
# ==========================================

image_paths = []
labels = []

for class_index, class_name in enumerate(CLASSES):

    class_folder = DATA_DIR / class_name

    if not class_folder.exists():
        raise FileNotFoundError(
            f"Missing class folder: {class_folder}"
        )

    files = sorted(class_folder.glob("*.png"))

    print(f"{class_name}: {len(files)} images")

    image_paths.extend(files)
    labels.extend([class_index] * len(files))

if not image_paths:
    raise RuntimeError("No preprocessed images found!")


# ==========================================
# 4. TRAIN / VALIDATION SPLIT
# ==========================================

train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=labels
)

print("\nTraining images:", len(train_paths))
print("Validation images:", len(val_paths))


# ==========================================
# 5. CUSTOM DATASET
# ==========================================

class BrainMRIDataset(Dataset):

    def __init__(self, paths, labels):

        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):

        image_path = self.paths[index]

        with Image.open(image_path) as img:
            image = img.convert("L").resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )
            image = np.array(image, dtype=np.float32) / 255.0

        # Shape: [1, 224, 224]
        image = torch.from_numpy(image).unsqueeze(0)

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


train_dataset = BrainMRIDataset(train_paths, train_labels)
val_dataset = BrainMRIDataset(val_paths, val_labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 6. LIGHTWEIGHT CNN ARCHITECTURE
# ==========================================

class BrainTumorCNN(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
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
# 7. INITIALIZE MODEL
# ==========================================

model = BrainTumorCNN(num_classes=len(CLASSES))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nDevice:", DEVICE)
print("CNN model initialized successfully.")


# ==========================================
# 8. TRAINING AND VALIDATION
# ==========================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}

best_val_acc = 0.0

for epoch in range(EPOCHS):

    # Training
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in train_loader:

        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == targets).sum().item()
        total += targets.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # Validation
    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, targets in val_loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, targets)

            val_running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == targets
            ).sum().item()

            val_total += targets.size(0)

    val_loss = val_running_loss / val_total
    val_acc = val_correct / val_total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_acc:.4f}"
    )

    # Save best validation model
    if val_acc > best_val_acc:

        best_val_acc = val_acc

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "image_size": IMAGE_SIZE,
                "best_val_accuracy": best_val_acc
            },
            MODEL_DIR / "brain_mri_cnn.pth"
        )

        print("Best model checkpoint saved!")


# ==========================================
# 9. SAVE TRAINING GRAPHS
# ==========================================

epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(9, 5))

plt.plot(
    epochs_range,
    history["train_acc"],
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    history["val_acc"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    OUTPUT_DIR / "cnn_accuracy.png",
    dpi=150
)

plt.close()


plt.figure(figsize=(9, 5))

plt.plot(
    epochs_range,
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Loss")
plt.legend()
plt.grid()

plt.savefig(
    OUTPUT_DIR / "cnn_loss.png",
    dpi=150
)

plt.close()


# ==========================================
# 10. VALIDATION CLASSIFICATION REPORT
# ==========================================

checkpoint = torch.load(
    MODEL_DIR / "brain_mri_cnn.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_predictions = []
all_targets = []

with torch.no_grad():

    for images, targets in val_loader:

        outputs = model(images.to(DEVICE))

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_targets.extend(targets.tolist())


print("\n========== VALIDATION REPORT ==========")

print(
    classification_report(
        all_targets,
        all_predictions,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0
    )
)


# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_targets,
    all_predictions,
    labels=list(range(len(CLASSES)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

fig, ax = plt.subplots(figsize=(8, 7))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("CNN Validation Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cnn_confusion_matrix.png",
    dpi=150
)

plt.close()

print("\n========== TRAINING COMPLETE ==========")
print("Best validation accuracy:", best_val_acc)
print("Saved model:", MODEL_DIR / "brain_mri_cnn.pth")
print("Saved graphs:", OUTPUT_DIR)
