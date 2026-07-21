from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FOD-YOLO11 on an independent image set.")
    parser.add_argument("--images", type=Path, default=Path("evaluation/images"))
    parser.add_argument("--labels", type=Path, default=Path("evaluation/labels.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/fod_yolo11n_fod_a_v1.pt"))
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/results.csv"))
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.labels.is_file():
        raise FileNotFoundError(f"Label CSV not found: {args.labels}")

    with args.labels.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    required = {"filename", "has_fod", "expected_class"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("CSV must contain: filename,has_fod,expected_class")

    model = YOLO(str(args.model))
    results_rows: list[dict[str, object]] = []
    tp = fp = fn = tn = 0

    for row in rows:
        image_path = args.images / row["filename"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        truth = as_bool(row["has_fod"])
        expected_class = row["expected_class"].strip()
        prediction = model.predict(source=str(image_path), conf=args.conf, verbose=False)[0]

        detections: list[tuple[str, float]] = []
        if prediction.boxes is not None:
            for class_id, confidence in zip(prediction.boxes.cls.tolist(), prediction.boxes.conf.tolist()):
                detections.append((str(model.names[int(class_id)]), float(confidence)))

        predicted = bool(detections)
        best_label, best_conf = max(detections, key=lambda item: item[1]) if detections else ("", 0.0)
        class_match = bool(predicted and (not expected_class or best_label.lower() == expected_class.lower()))

        if truth and predicted:
            tp += 1
            outcome = "TP"
        elif not truth and predicted:
            fp += 1
            outcome = "FP"
        elif truth and not predicted:
            fn += 1
            outcome = "FN"
        else:
            tn += 1
            outcome = "TN"

        results_rows.append(
            {
                "filename": row["filename"],
                "has_fod": truth,
                "expected_class": expected_class,
                "predicted_fod": predicted,
                "predicted_class": best_label,
                "confidence": round(best_conf, 4),
                "class_match": class_match,
                "outcome": outcome,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results_rows[0]))
        writer.writeheader()
        writer.writerows(results_rows)

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    false_alarm_rate = safe_div(fp, fp + tn)
    accuracy = safe_div(tp + tn, tp + fp + fn + tn)

    print(f"Images: {len(rows)}")
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Precision:        {precision:.3f}")
    print(f"Recall:           {recall:.3f}")
    print(f"Specificity:      {specificity:.3f}")
    print(f"False alarm rate: {false_alarm_rate:.3f}")
    print(f"Accuracy:         {accuracy:.3f}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
