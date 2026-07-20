from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_NORMAL_DIR = PROJECT_ROOT / "data" / "anomaly" / "train" / "normal"
ABNORMAL_TEST_DIR = PROJECT_ROOT / "data" / "anomaly" / "test" / "abnormal"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def find_source_image() -> Path:
    candidates = [
        path
        for path in TRAIN_NORMAL_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not path.name.startswith("aug_")
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No original normal image found in: {TRAIN_NORMAL_DIR}"
        )
    return sorted(candidates)[0]


def main() -> None:
    ABNORMAL_TEST_DIR.mkdir(parents=True, exist_ok=True)

    source_path = find_source_image()
    image = Image.open(source_path)
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size

    drawing = ImageDraw.Draw(image)

    center_x = int(width * 0.58)
    center_y = int(height * 0.78)
    object_width = max(18, int(width * 0.045))
    object_height = max(12, int(height * 0.035))

    polygon = [
        (center_x - object_width // 2, center_y),
        (center_x - object_width // 4, center_y - object_height // 2),
        (center_x + object_width // 3, center_y - object_height // 3),
        (center_x + object_width // 2, center_y + object_height // 3),
        (center_x, center_y + object_height // 2),
        (center_x - object_width // 2, center_y + object_height // 4),
    ]

    shadow_offset_x = max(2, width // 400)
    shadow_offset_y = max(2, height // 300)
    shadow = [(x + shadow_offset_x, y + shadow_offset_y) for x, y in polygon]

    drawing.polygon(shadow, fill=(65, 65, 65))
    drawing.polygon(polygon, fill=(20, 20, 20))
    drawing.line(polygon + [polygon[0]], fill=(5, 5, 5), width=2)

    output_path = ABNORMAL_TEST_DIR / "synthetic_fod_test.jpg"
    image.save(output_path, quality=95)

    print(f"Source image: {source_path.name}")
    print(f"Created abnormal test image: {output_path}")
    print("Synthetic FOD test image preparation completed.")


if __name__ == "__main__":
    main()
