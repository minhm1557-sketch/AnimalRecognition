from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "animal_model.pth"
CLASS_NAMES_PATH = ROOT_DIR / "configs" / "class_names.json"

# Cấu hình phù hợp để bắt đầu huấn luyện trên CPU.
IMAGE_SIZE = 96
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.001
NUM_WORKERS = 0
DEVICE = torch.device("cpu")
