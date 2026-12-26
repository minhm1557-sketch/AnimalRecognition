import random
import shutil
from pathlib import Path

from configs.config import (
    CLEAN_IMAGES_DIR,
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    RANDOM_SEED,
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def split_dataset():


    if not CLEAN_IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Khong tim thay dataset: {CLEAN_IMAGES_DIR}"
        )

    if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-6:
        raise ValueError("Tong cac ti le phai bang 1.")

    class_dirs = sorted(
        folder for folder in CLEAN_IMAGES_DIR.iterdir()
        if folder.is_dir()
    )

    if len(class_dirs) < 2:
        raise ValueError("Can it nhat 2 loai dong vat.")

    # Kiểm tra dữ liệu trước khi chia
    class_images = {}

    for class_dir in class_dirs:
        images = sorted(
            path for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if len(images) < 3:
            raise ValueError(
                f"Lop {class_dir.name} chi co {len(images)} anh. "
                "Can it nhat 3 anh de chia train, val, test."
            )

        class_images[class_dir.name] = images

    # Xóa dataset cũ để tránh ảnh cũ bị giữ lại
    for folder in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    rng = random.Random(RANDOM_SEED)

    total_images = 0

    for class_name, images in class_images.items():

        rng.shuffle(images)

        total = len(images)

        # Đảm bảo mỗi tập có ít nhất 1 ảnh
        train_count = max(1, int(total * TRAIN_RATIO))
        val_count = max(1, int(total * VAL_RATIO))

        # Phần còn lại dành cho test
        test_count = total - train_count - val_count

        # Điều chỉnh nếu test không đủ ảnh
        if test_count < 1:
            train_count = total - 2
            val_count = 1
            test_count = 1

        train_images = images[:train_count]

        val_images = images[
            train_count:train_count + val_count
        ]

        test_images = images[
            train_count + val_count:
        ]

        split_groups = {
            TRAIN_DIR: train_images,
            VAL_DIR: val_images,
            TEST_DIR: test_images,
        }

        for destination, group in split_groups.items():

            class_folder = destination / class_name
            class_folder.mkdir(parents=True, exist_ok=True)

            for image_path in group:
                shutil.copy2(
                    image_path,
                    class_folder / image_path.name
                )

        print(
            f"{class_name:20} | "
            f"Train: {len(train_images):4} | "
            f"Val: {len(val_images):4} | "
            f"Test: {len(test_images):4}"
        )

        total_images += total

    print("\n========== SPLIT COMPLETED ==========")
    print(f"Total images: {total_images}")
    print(f"Train: {TRAIN_DIR}")
    print(f"Validation: {VAL_DIR}")
    print(f"Test: {TEST_DIR}")


if __name__ == "__main__":
    split_dataset()