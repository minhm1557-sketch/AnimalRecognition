import json
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from configs.config import MODEL_DIR, MODEL_PATH, CLASS_NAMES_PATH, EPOCHS, LEARNING_RATE, DEVICE
from .dataset import create_dataloaders
from .model import AnimalCNN

def run_epoch(model, loader, criterion, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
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
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, _, class_names = create_dataloaders()

    model = AnimalCNN(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_accuracy = -1.0

    print(f"So lop: {len(class_names)}")
    print(f"Ten lop: {class_names}")
    print(f"Thiet bi: {DEVICE}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.2%} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.2%}"
        )

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
            }, MODEL_PATH)
            with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
                json.dump(class_names, f, ensure_ascii=False, indent=2)
            print(f"Da luu mo hinh tot nhat: {MODEL_PATH}")

    print(f"Hoan tat. Validation accuracy tot nhat: {best_val_accuracy:.2%}")

if __name__ == "__main__":
    main()
