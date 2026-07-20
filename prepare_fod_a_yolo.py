from __future__ import annotations

import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
VOC_ROOT = (
    PROJECT_ROOT
    / "data"
    / "FOD-A"
    / "FODPascalVOCFormat-V.2.1"
    / "VOC2007"
)
OUTPUT_ROOT = PROJECT_ROOT / "data" / "FOD-A" / "yolo"
VAL_RATIO = 0.20
RANDOM_SEED = 42


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def annotation_path(image_id: str) -> Path:
    return VOC_ROOT / "Annotations" / f"{image_id}.xml"


def image_path(image_id: str) -> Path:
    image_dir = VOC_ROOT / "JPEGImages"
    for suffix in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        candidate = image_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Image not found for ID: {image_id}")


def discover_classes(image_ids: list[str]) -> list[str]:
    class_names: set[str] = set()
    for index, image_id in enumerate(image_ids, start=1):
        root = ET.parse(annotation_path(image_id)).getroot()
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if name:
                class_names.add(name)
        if index % 5000 == 0:
            print(f"Scanned {index}/{len(image_ids)} annotations for class names...")
    return sorted(class_names, key=str.casefold)


def convert_annotation(xml_path: Path, class_to_id: dict[str, int]) -> tuple[list[str], Counter[str]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")

    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in {xml_path}: {width}x{height}")

    lines: list[str] = []
    counts: Counter[str] = Counter()

    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if not class_name or class_name not in class_to_id or box is None:
            continue

        xmin = max(0.0, min(width, float(box.findtext("xmin", "0"))))
        ymin = max(0.0, min(height, float(box.findtext("ymin", "0"))))
        xmax = max(0.0, min(width, float(box.findtext("xmax", "0"))))
        ymax = max(0.0, min(height, float(box.findtext("ymax", "0"))))
        if xmax <= xmin or ymax <= ymin:
            continue

        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        lines.append(
            f"{class_to_id[class_name]} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )
        counts[class_name] += 1

    return lines, counts


def prepare_split(split_name: str, image_ids: list[str], class_to_id: dict[str, int]) -> dict:
    images_out = OUTPUT_ROOT / "images" / split_name
    labels_out = OUTPUT_ROOT / "labels" / split_name
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    object_counts: Counter[str] = Counter()
    missing_or_invalid: list[dict[str, str]] = []
    converted = 0

    for index, image_id in enumerate(image_ids, start=1):
        try:
            source_image = image_path(image_id)
            label_lines, counts = convert_annotation(annotation_path(image_id), class_to_id)
            shutil.copy2(source_image, images_out / source_image.name)
            (labels_out / f"{image_id}.txt").write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )
            object_counts.update(counts)
            converted += 1
        except (FileNotFoundError, ET.ParseError, ValueError) as exc:
            missing_or_invalid.append({"image_id": image_id, "error": str(exc)})

        if index % 1000 == 0 or index == len(image_ids):
            print(f"{split_name}: {index}/{len(image_ids)} processed")

    return {
        "requested_images": len(image_ids),
        "converted_images": converted,
        "missing_or_invalid": missing_or_invalid,
        "objects_per_class": dict(sorted(object_counts.items(), key=lambda item: item[0].casefold())),
    }


def write_dataset_yaml(class_names: list[str]) -> Path:
    yaml_path = OUTPUT_ROOT / "fod_a.yaml"
    lines = [
        f"path: {OUTPUT_ROOT.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    lines.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(class_names))
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def main() -> None:
    trainval_file = VOC_ROOT / "ImageSets" / "Main" / "trainval.txt"
    test_file = VOC_ROOT / "ImageSets" / "Main" / "test.txt"
    required_paths = [VOC_ROOT / "Annotations", VOC_ROOT / "JPEGImages", trainval_file, test_file]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Required FOD-A paths are missing:\n" + "\n".join(missing))

    trainval_ids = read_ids(trainval_file)
    test_ids = read_ids(test_file)
    all_ids = list(dict.fromkeys(trainval_ids + test_ids))

    print("Discovering FOD-A classes...")
    class_names = discover_classes(all_ids)
    class_to_id = {name: index for index, name in enumerate(class_names)}
    print(f"Found {len(class_names)} classes: {class_names}")

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(trainval_ids)
    val_count = round(len(trainval_ids) * VAL_RATIO)
    val_ids = trainval_ids[:val_count]
    train_ids = trainval_ids[val_count:]

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": str(VOC_ROOT),
        "output": str(OUTPUT_ROOT),
        "random_seed": RANDOM_SEED,
        "validation_ratio": VAL_RATIO,
        "classes": class_names,
        "splits": {},
    }

    summary["splits"]["train"] = prepare_split("train", train_ids, class_to_id)
    summary["splits"]["val"] = prepare_split("val", val_ids, class_to_id)
    summary["splits"]["test"] = prepare_split("test", test_ids, class_to_id)

    yaml_path = write_dataset_yaml(class_names)
    summary_path = OUTPUT_ROOT / "conversion_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nFOD-A conversion completed.")
    print(f"Dataset YAML: {yaml_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
