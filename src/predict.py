from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

from configs.config import MODEL_PATH, IMAGE_SIZE, DEVICE
from .model import AnimalCNN

_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {MODEL_PATH}. Hãy huấn luyện bằng python -m src.train trước."
        )

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint["class_names"]
    model = AnimalCNN(num_classes=len(class_names)).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names

def predict_image(image_path: Path) -> dict:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")

    model, class_names = load_model()
    image = Image.open(image_path).convert("RGB")
    tensor = _transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        confidence, index = probabilities.max(dim=0)

    return {
        "label": class_names[index.item()],
        "confidence": float(confidence.item()),
        "probabilities": {
            name: float(probabilities[i].item())
            for i, name in enumerate(class_names)
        },
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, help="Đường dẫn ảnh cần dự đoán")
    args = parser.parse_args()
    result = predict_image(args.image)
    print(f"Dự đoán: {result['label']}")
    print(f"Độ tin cậy: {result['confidence']:.2%}")
