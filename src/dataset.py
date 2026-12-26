from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from configs.config import TRAIN_DIR, VAL_DIR, TEST_DIR, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS

def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return train_transform, eval_transform

def create_dataloaders():
    for folder in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        if not folder.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {folder}")

    train_transform, eval_transform = build_transforms()
    train_data = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_data = datasets.ImageFolder(VAL_DIR, transform=eval_transform)
    test_data = datasets.ImageFolder(TEST_DIR, transform=eval_transform)

    if len(train_data.classes) < 2:
        raise ValueError("Cần ít nhất 2 thư mục lớp trong dataset/train.")

    # ImageFolder sắp xếp tên thư mục theo alphabet; ba tập phải có cùng lớp.
    if train_data.class_to_idx != val_data.class_to_idx or train_data.class_to_idx != test_data.class_to_idx:
        raise ValueError("Các thư mục train, val và test phải có cùng tên lớp.")

    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS
    )
    test_loader = DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS
    )
    return train_loader, val_loader, test_loader, train_data.classes
