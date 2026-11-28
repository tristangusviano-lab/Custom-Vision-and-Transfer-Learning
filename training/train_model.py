import os

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# ==========================================
# PATHS AND CONFIGURATION
# ==========================================

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TRAIN_DIR = os.path.join(
    PROJECT_DIR, "dataset_split", "train"
)

VALIDATION_DIR = os.path.join(
    PROJECT_DIR, "dataset_split", "validation"
)

EXPORT_DIR = os.path.join(
    PROJECT_DIR, "model"
)

MODEL_NAME = "custom_vision_model.pth"
LABEL_NAME = "labels.txt"

EXPECTED_CLASSES = {"mouse", "phone", "bottle"}

EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 0.001
INPUT_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def get_classes(folder):
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    return {
        name for name in os.listdir(folder)
        if os.path.isdir(os.path.join(folder, name))
    }


def build_model(class_count, pretrained):
    weights = (
        models.MobileNet_V2_Weights.DEFAULT
        if pretrained
        else None
    )
    model = models.mobilenet_v2(weights=weights)

    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier[1] = nn.Linear(
        model.last_channel,
        class_count
    )
    return model


def run_epoch(model, data_loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    model.features.eval()

    total_loss = 0.0
    total_correct = 0
    total_images = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_images += batch_size

    if total_images == 0:
        raise ValueError("Dataset contains no images.")

    return total_loss / total_images, total_correct / total_images


def main():
    torch.manual_seed(42)

    train_classes = get_classes(TRAIN_DIR)
    validation_classes = get_classes(VALIDATION_DIR)

    if train_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected training classes: {train_classes}"
        )

    if validation_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected validation classes: {validation_classes}"
        )

    print("Dataset folders verified.")
    print("\nLoading training images...")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
    ])

    validation_transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
    ])

    train_data = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )
    validation_data = datasets.ImageFolder(
        VALIDATION_DIR,
        transform=validation_transform
    )

    class_names = train_data.classes
    if validation_data.classes != class_names:
        raise ValueError(
            "Training and validation label orders do not match."
        )

    if set(class_names) != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected model labels: {class_names}"
        )

    print("Class order:", class_names)
    print("Training images:", len(train_data))
    print("Validation images:", len(validation_data))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Training device:", device)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    # ==========================================
    # CONFIGURE MODEL
    # ==========================================

    model = build_model(
        class_count=len(class_names),
        pretrained=True
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE
    )

    # ==========================================
    # TRAIN
    # ==========================================

    print("\nStarting training...")

    os.makedirs(EXPORT_DIR, exist_ok=True)
    model_path = os.path.join(EXPORT_DIR, MODEL_NAME)
    best_validation_loss = float("inf")

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model,
            validation_loader,
            criterion,
            device
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} - "
            f"loss: {train_loss:.4f}, "
            f"accuracy: {train_accuracy * 100:.2f}%, "
            f"validation loss: {validation_loss:.4f}, "
            f"validation accuracy: {validation_accuracy * 100:.2f}%"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "architecture": "mobilenet_v2",
                    "input_size": INPUT_SIZE,
                    "class_names": class_names,
                    "model_state_dict": model.state_dict()
                },
                model_path
            )

    print("\nTraining completed!")

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_loss, validation_accuracy = run_epoch(
        model,
        validation_loader,
        criterion,
        device
    )

    print(f"Validation loss: {validation_loss}")
    print(f"Validation accuracy: {validation_accuracy * 100:.2f}%")

    # ==========================================
    # EXPORT MODEL AND LABELS
    # ==========================================

    label_path = os.path.join(EXPORT_DIR, LABEL_NAME)
    with open(label_path, "w", encoding="utf-8") as file:
        file.write("\n".join(class_names) + "\n")

    print("\n================================")
    print("MODEL EXPORT COMPLETED")
    print("================================")
    print("Classes:", class_names)
    print("PyTorch model:", model_path)
    print("Labels:", label_path)


if __name__ == "__main__":
    main()
