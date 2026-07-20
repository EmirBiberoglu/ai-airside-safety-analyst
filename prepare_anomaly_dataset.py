from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_ROOT / "data" / "anomaly" / "train" / "normal"
TEST_DIR = PROJECT_ROOT / "data" / "anomaly" / "test" / "normal"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
TRAIN_VARIANTS = 24
TEST_VARIANTS = 6
RANDOM_SEED = 42


def find_source_image() -> Path:
    candidates = [
        path
        for path in TRAIN_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not path.name.startswith("aug_")
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No source image found in: {TRAIN_DIR}\n"
            "Place one normal apron/runway image in that folder first."
        )
    return sorted(candidates)[0]


def mild_augmentation(image: Image.Image, rng: random.Random) -> Image.Image:
    result = image.copy().convert("RGB")

    brightness = rng.uniform(0.88, 1.12)
    contrast = rng.uniform(0.90, 1.10)
    result = ImageEnhance.Brightness(result).enhance(brightness)
    result = ImageEnhance.Contrast(result).enhance(contrast)

    width, height = result.size
    crop_ratio = rng.uniform(0.00, 0.025)
    crop_x = int(width * crop_ratio)
    crop_y = int(height * crop_ratio)

    left = rng.randint(0, crop_x) if crop_x > 0 else 0
    top = rng.randint(0, crop_y) if crop_y > 0 else 0
    right = width - (crop_x - left)
    bottom = height - (crop_y - top)

    if right > left and bottom > top:
        result = result.crop((left, top, right, bottom))
        result = result.resize((width, height), Image.Resampling.LANCZOS)

    angle = rng.uniform(-1.5, 1.5)
    result = result.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(0, 0, 0),
    )

    return ImageOps.exif_transpose(result)


def clean_generated_files(directory: Path, prefixes: tuple[str, ...]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.iterdir():
        if path.is_file() and path.name.startswith(prefixes):
            path.unlink()


def main() -> None:
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    source_path = find_source_image()
    source_image = Image.open(source_path)
    source_image = ImageOps.exif_transpose(source_image).convert("RGB")

    clean_generated_files(TRAIN_DIR, ("aug_",))
    clean_generated_files(TEST_DIR, ("normal_test_",))

    rng = random.Random(RANDOM_SEED)

    for index in range(1, TRAIN_VARIANTS + 1):
        augmented = mild_augmentation(source_image, rng)
        output_path = TRAIN_DIR / f"aug_{index:03d}.jpg"
        augmented.save(output_path, quality=94)

    for index in range(1, TEST_VARIANTS + 1):
        augmented = mild_augmentation(source_image, rng)
        output_path = TEST_DIR / f"normal_test_{index:03d}.jpg"
        augmented.save(output_path, quality=94)

    print(f"Source image: {source_path.name}")
    print(f"Generated train variants: {TRAIN_VARIANTS}")
    print(f"Generated normal test variants: {TEST_VARIANTS}")
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()
