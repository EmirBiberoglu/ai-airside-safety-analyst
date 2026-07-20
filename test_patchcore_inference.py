from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "patchcore_airside_prototype.ckpt"
TEST_IMAGE_PATH = (
    PROJECT_ROOT
    / "data"
    / "anomaly"
    / "test"
    / "abnormal"
    / "synthetic_fod_test.jpg"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "patchcore_inference"
HEATMAP_PATH = OUTPUT_DIR / "synthetic_fod_heatmap.png"
OVERLAY_PATH = OUTPUT_DIR / "synthetic_fod_overlay.png"
SUMMARY_PATH = OUTPUT_DIR / "synthetic_fod_result.txt"


def to_numpy(value: Any) -> np.ndarray:
    """Convert tensor-like Anomalib outputs to a NumPy array."""
    if value is None:
        raise ValueError("Prediction output is missing.")

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()

    return np.asarray(value)


def first_scalar(value: Any) -> float:
    array = to_numpy(value).reshape(-1)
    if array.size == 0:
        raise ValueError("Prediction scalar output is empty.")
    return float(array[0])


def extract_first_map(value: Any) -> np.ndarray:
    array = to_numpy(value)

    # Accept common layouts: [B, 1, H, W], [B, H, W], [1, H, W], [H, W].
    while array.ndim > 2:
        array = array[0]

    if array.ndim != 2:
        raise ValueError(f"Unexpected anomaly map shape: {array.shape}")

    return array.astype(np.float32)


def normalize_map(anomaly_map: np.ndarray) -> np.ndarray:
    minimum = float(np.min(anomaly_map))
    maximum = float(np.max(anomaly_map))

    if maximum - minimum < 1e-8:
        return np.zeros_like(anomaly_map, dtype=np.float32)

    return (anomaly_map - minimum) / (maximum - minimum)


def create_heatmap(normalized_map: np.ndarray) -> Image.Image:
    """Create a simple blue-to-red heatmap without external plotting packages."""
    red = np.clip(normalized_map * 2.0, 0.0, 1.0)
    blue = np.clip((1.0 - normalized_map) * 2.0, 0.0, 1.0)
    green = 1.0 - np.abs(normalized_map - 0.5) * 2.0

    rgb = np.stack([red, green, blue], axis=-1)
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def main() -> None:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    if not TEST_IMAGE_PATH.exists():
        raise FileNotFoundError(f"Test image not found: {TEST_IMAGE_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PATCHCORE SYNTHETIC FOD INFERENCE")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Test image: {TEST_IMAGE_PATH}")
    print("Device: CPU")
    print("=" * 70)

    dataset = PredictDataset(
        path=TEST_IMAGE_PATH,
        image_size=(256, 256),
    )

    # Keep architecture settings aligned with the training script.
    model = Patchcore(
        backbone="resnet18",
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=0.10,
        num_neighbors=5,
    )

    engine = Engine(
        default_root_dir=OUTPUT_DIR,
        accelerator="cpu",
        devices=1,
        logger=False,
    )

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        ckpt_path=CHECKPOINT_PATH,
        return_predictions=True,
    )

    if not predictions:
        raise RuntimeError("Anomalib returned no predictions.")

    prediction = predictions[0]

    anomaly_map = extract_first_map(prediction.anomaly_map)
    pred_score = first_scalar(prediction.pred_score)
    pred_label = int(round(first_scalar(prediction.pred_label)))

    normalized_map = normalize_map(anomaly_map)
    heatmap = create_heatmap(normalized_map)

    original = Image.open(TEST_IMAGE_PATH)
    original = ImageOps.exif_transpose(original).convert("RGB")

    heatmap_resized = heatmap.resize(original.size, Image.Resampling.BILINEAR)
    overlay = Image.blend(original, heatmap_resized, alpha=0.42)

    heatmap_resized.save(HEATMAP_PATH)
    overlay.save(OVERLAY_PATH)

    label_text = "ANOMALOUS" if pred_label == 1 else "NORMAL"
    summary = (
        "PatchCore Synthetic FOD Test\n"
        f"Prediction label: {label_text}\n"
        f"Prediction score: {pred_score:.6f}\n"
        f"Anomaly map minimum: {float(np.min(anomaly_map)):.6f}\n"
        f"Anomaly map maximum: {float(np.max(anomaly_map)):.6f}\n"
        f"Heatmap: {HEATMAP_PATH}\n"
        f"Overlay: {OVERLAY_PATH}\n"
        "\n"
        "Important: This is a pipeline prototype trained from augmented copies "
        "of one source image. Its score is not production-calibrated.\n"
    )
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print(summary)
    print("=" * 70)
    print("PATCHCORE INFERENCE COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
