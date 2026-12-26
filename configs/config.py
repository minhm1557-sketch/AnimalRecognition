from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent

# Dataset source
DATASET_SOURCE_DIR = ROOT_DIR / "dataset_source"
CLEAN_IMAGES_DIR = DATASET_SOURCE_DIR / "clean_images"

# Dataset
DATASET_DIR = ROOT_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

# Model
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "animal_model.pth"
CLASS_NAMES_PATH = ROOT_DIR / "configs" / "class_names.json"

# Dataset splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Training
IMAGE_SIZE = 96
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.001
NUM_WORKERS = 0
DEVICE = torch.device("cpu")