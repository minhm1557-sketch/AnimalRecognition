import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from configs.config import MODEL_PATH, DEVICE
from .dataset import create_dataloaders
from .model import AnimalCNN

def main():
    _, _, test_loader, class_names = create_dataloaders()

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Chưa có model. Hãy chạy python -m src.train trước.")

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model = AnimalCNN(num_classes=len(checkpoint["class_names"])).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            predictions = outputs.argmax(dim=1).cpu()
            y_true.extend(labels.tolist())
            y_pred.extend(predictions.tolist())

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    main()
