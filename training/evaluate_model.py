import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "model", "custom_vision_model.pth"
)

LABEL_PATH = os.path.join(
    PROJECT_DIR, "model", "labels.txt"
)

TEST_DIR = os.path.join(
    PROJECT_DIR, "dataset_split", "test"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR, "model", "evaluation"
)

BATCH_SIZE = 16
INPUT_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def create_classification_report(confusion, class_names):
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted != 0
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0
    )
    f1_score = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    total = int(support.sum())
    macro = (
        precision.mean(),
        recall.mean(),
        f1_score.mean()
    )
    weighted = (
        np.average(precision, weights=support),
        np.average(recall, weights=support),
        np.average(f1_score, weights=support)
    )

    print(
        f"{'':>15} {'precision':>10} {'recall':>10} "
        f"{'f1-score':>10} {'support':>10}"
    )
    for index, class_name in enumerate(class_names):
        print(
            f"{class_name:>15} {precision[index]:>10.2f} "
            f"{recall[index]:>10.2f} {f1_score[index]:>10.2f} "
            f"{support[index]:>10d}"
        )

    print(
        f"{'macro avg':>15} {macro[0]:>10.2f} "
        f"{macro[1]:>10.2f} {macro[2]:>10.2f} "
        f"{total:>10d}"
    )
    print(
        f"{'weighted avg':>15} {weighted[0]:>10.2f} "
        f"{weighted[1]:>10.2f} {weighted[2]:>10.2f} "
        f"{total:>10d}"
    )


def main():
    # ==========================================
    # LOAD LABELS
    # ==========================================

    if not os.path.exists(LABEL_PATH):
        raise FileNotFoundError("labels.txt not found.")

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        class_names = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if not class_names:
        raise ValueError("labels.txt contains no class names.")

    print("Classes:", class_names)

    # ==========================================
    # CHECK FILES
    # ==========================================

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("PyTorch model not found.")

    if not os.path.isdir(TEST_DIR):
        raise FileNotFoundError("Test dataset not found.")

    for class_name in class_names:
        class_folder = os.path.join(TEST_DIR, class_name)
        if not os.path.isdir(class_folder):
            raise FileNotFoundError(
                f"Missing class folder: {class_folder}"
            )

    # ==========================================
    # CREATE PYTORCH CLASSIFIER
    # ==========================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    if checkpoint.get("architecture") != "mobilenet_v2":
        raise ValueError("Unsupported model architecture in checkpoint.")

    if checkpoint.get("class_names") != class_names:
        raise ValueError(
            "Model class order does not match labels.txt."
        )

    input_size = checkpoint.get("input_size", INPUT_SIZE)

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(
        model.last_channel,
        len(class_names)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    test_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
    ])
    test_data = datasets.ImageFolder(
        TEST_DIR,
        transform=test_transform,
        is_valid_file=lambda path: path.lower().endswith(
            IMAGE_EXTENSIONS
        )
    )

    if test_data.classes != class_names:
        raise ValueError(
            "Test dataset class order does not match labels.txt."
        )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nModel loaded successfully.")
    print("Evaluation device:", device)

    # ==========================================
    # EVALUATE TEST DATASET
    # ==========================================

    y_true = []
    y_pred = []
    confidences = []

    with torch.inference_mode():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            probabilities = torch.softmax(outputs, dim=1)
            batch_confidences, predictions = probabilities.max(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())
            confidences.extend(batch_confidences.cpu().tolist())

    if not y_true:
        raise ValueError("No test images were evaluated.")

    confusion = np.zeros(
        (len(class_names), len(class_names)),
        dtype=np.int64
    )
    for true_index, predicted_index in zip(y_true, y_pred):
        confusion[true_index, predicted_index] += 1

    accuracy = float(np.trace(confusion) / confusion.sum())
    conf_array = np.array(confidences, dtype=np.float64)

    print("\n========== TEST RESULTS ==========")
    print("Images evaluated:", len(y_true))
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        f"Confidence (mean / min): "
        f"{conf_array.mean() * 100:.2f}% / {conf_array.min() * 100:.2f}%"
    )
    print("\nClassification Report:\n")
    create_classification_report(confusion, class_names)

    # ==========================================
    # CONFUSION MATRIX
    # ==========================================

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Custom Vision AI - Confusion Matrix"
    )
    plt.setp(
        axis.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

    threshold = confusion.max() / 2
    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            axis.text(
                column,
                row,
                f"{confusion[row, column]:d}",
                ha="center",
                va="center",
                color="white" if confusion[row, column] > threshold else "black"
            )

    figure.tight_layout()

    matrix_path = os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
    figure.savefig(matrix_path, dpi=300)
    plt.show()
    plt.close(figure)

    print("\nConfusion matrix saved to:")
    print(matrix_path)


if __name__ == "__main__":
    main()
