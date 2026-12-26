import json
import torch
import torch.nn as nn

from torch.optim import Adam
from tqdm import tqdm

from configs.config import (
    MODEL_DIR,
    MODEL_PATH,
    CLASS_NAMES_PATH,
    EPOCHS,
    LEARNING_RATE,
    DEVICE,
)

from .dataset import create_dataloaders
from .model import AnimalCNN


def run_epoch(model, loader, criterion, optimizer=None):

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = (
        torch.enable_grad()
        if is_training
        else torch.no_grad()
    )

    with context:

        for images, labels in tqdm(loader, leave=False):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if is_training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    if total == 0:
        return 0.0, 0.0

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def train_model():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Đọc dữ liệu
    train_loader, val_loader, test_loader, class_names = (
        create_dataloaders()
    )

    # Khởi tạo model
    model = AnimalCNN(
        num_classes=len(class_names)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_accuracy = -1.0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    print("\n========== TRAINING INFORMATION ==========")
    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # TRAINING
    for epoch in range(1, EPOCHS + 1):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)

        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"\nEpoch [{epoch}/{EPOCHS}]"
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_acc:.2%}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_acc:.2%}"
        )

        # Lưu model tốt nhất
        if val_acc > best_val_accuracy:

            best_val_accuracy = val_acc

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                },
                MODEL_PATH
            )

            with open(
                CLASS_NAMES_PATH,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    class_names,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            print("Saved best model!")

    # Lưu lịch sử training
    history_path = MODEL_DIR / "training_history.json"

    with open(
        history_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    print("\n========== TRAINING COMPLETED ==========")

    print(
        f"Best Validation Accuracy: "
        f"{best_val_accuracy:.2%}"
    )

    # ĐÁNH GIÁ TEST BẰNG MODEL TỐT NHẤT
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test_loss, test_acc = run_epoch(
        model,
        test_loader,
        criterion
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2%}")

    return model


if __name__ == "__main__":
    train_model()