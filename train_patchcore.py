from __future__ import annotations

import shutil
from pathlib import Path

from anomalib.data import Folder
from anomalib.data.utils import TestSplitMode
from anomalib.engine import Engine
from anomalib.models import Patchcore


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "anomaly"
TRAIN_NORMAL_DIR = DATA_ROOT / "train" / "normal"
RESULTS_DIR = PROJECT_ROOT / "results" / "patchcore_prototype"
MODEL_DIR = PROJECT_ROOT / "models"
FINAL_CHECKPOINT = MODEL_DIR / "patchcore_airside_prototype.ckpt"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(
        1
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> None:
    train_count = count_images(TRAIN_NORMAL_DIR)
    if train_count < 10:
        raise RuntimeError(
            f"Not enough normal training images in {TRAIN_NORMAL_DIR}. "
            f"Found {train_count}; at least 10 are required for this prototype."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AIRSIDE PATCHCORE PROTOTYPE TRAINING")
    print(f"Normal training images: {train_count}")
    print(f"Dataset root: {DATA_ROOT}")
    print("Device: CPU")
    print("Backbone: resnet18")
    print("Purpose: pipeline validation only")
    print("=" * 70)

    # We currently have only normal images. Synthetic test anomalies allow
    # Anomalib to exercise thresholding and validation during this prototype.
    datamodule = Folder(
        name="airside_patchcore_prototype",
        root=DATA_ROOT,
        normal_dir="train/normal",
        test_split_mode=TestSplitMode.SYNTHETIC,
        train_batch_size=4,
        eval_batch_size=4,
        num_workers=0,
        seed=42,
    )

    # ResNet-18 is selected for the first CPU prototype. A larger backbone can
    # be evaluated after collecting real multi-camera normal data.
    model = Patchcore(
        backbone="resnet18",
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=0.10,
        num_neighbors=5,
    )

    engine = Engine(
        default_root_dir=RESULTS_DIR,
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
    )

    engine.fit(model=model, datamodule=datamodule)

    # Save a stable, predictable checkpoint path for later Streamlit inference.
    engine.trainer.save_checkpoint(str(FINAL_CHECKPOINT))

    if not FINAL_CHECKPOINT.exists():
        raise RuntimeError("Training finished, but the checkpoint was not created.")

    # Also preserve any Anomalib-generated checkpoint for debugging.
    generated_checkpoints = sorted(
        RESULTS_DIR.rglob("*.ckpt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if generated_checkpoints:
        generated_copy = MODEL_DIR / "patchcore_airside_anomalib_generated.ckpt"
        source_checkpoint = generated_checkpoints[0]
        if source_checkpoint.resolve() != generated_copy.resolve():
            shutil.copy2(source_checkpoint, generated_copy)

    print("=" * 70)
    print("PATCHCORE TRAINING COMPLETED")
    print(f"Stable checkpoint: {FINAL_CHECKPOINT}")
    print("Next step: run inference and generate an anomaly heatmap.")
    print("=" * 70)


if __name__ == "__main__":
    main()
