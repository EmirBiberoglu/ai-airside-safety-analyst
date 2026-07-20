import base64
import hashlib
import json
import re
import tempfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore


OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_VERSION_URL = "http://localhost:11434/api/version"
DEFAULT_MODEL = "gemma4:e4b"

RISK_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}

PROJECT_ROOT = Path(__file__).resolve().parent
PATCHCORE_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "patchcore_airside_prototype.ckpt"
PATCHCORE_RESULTS_DIR = PROJECT_ROOT / "results" / "patchcore_streamlit"
PATCHCORE_IMAGE_SIZE = (256, 256)

FOD_MODEL_PATH = PROJECT_ROOT / "models" / "fod_yolo11n_fod_a_v1.pt"
FOD_IMAGE_SIZE = 320
FOD_CLASS_NAMES = {
    "adjustableclamp",
    "adjustablewrench",
    "battery",
    "bolt",
    "boltnutset",
    "boltwasherset",
    "clamppart",
    "cutter",
    "fuelcap",
    "hammer",
    "hose",
    "label",
    "luggagepart",
    "luggagetag",
    "metalpart",
    "metalsheet",
    "nail",
    "nut",
    "paintchip",
    "pen",
    "plasticpart",
    "pliers",
    "rock",
    "screw",
    "screwdriver",
    "sodacan",
    "tape",
    "washer",
    "wire",
    "wood",
    "wrench",
}

YOLOE_MODEL_NAME = "yoloe-11s-seg.pt"
YOLOE_IMAGE_SIZE = 1280
DEFAULT_YOLOE_PROMPTS = (
    "traffic cone",
    "debris",
    "foreign object debris",
    "unattended object",
    "unknown object",
    "unidentified object",
    "tool",
    "cable",
    "hose",
    "bag",
    "baggage cart",
    "ladder",
    "wheel chock",
    "safety barrier",
    "pallet",
    "cargo container",
    "metal object",
    "plastic object",
    "bird",
    "animal",
    "person",
    "ground support vehicle",
)


# COCO labels produced by the current general-purpose YOLOv8s model.
# Airport-specific classes will later be added through fine-tuning.
YOLO_OBJECT_MAP = {
    "airplane": "aircraft",
    "person": "person",
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "motorcycle": "vehicle",
    "bicycle": "vehicle",
    "bird": "wildlife",
    "cat": "wildlife",
    "dog": "wildlife",
    "suitcase": "fod",
    "backpack": "fod",
    "handbag": "fod",
    "bottle": "fod",
    "cup": "fod",
    "umbrella": "fod",
    "chair": "fod",
    "cell phone": "fod",
    "book": "fod",
    "laptop": "fod",
    "sports ball": "fod",
    "skateboard": "fod",
    "kite": "fod",
}

OBJECT_PATTERNS = [
    ("wildlife", ("bird", "birds", "animal", "wildlife", "dog", "cat")),
    (
        "unattended_object",
        (
            "unattended",
            "abandoned object",
            "unattended baggage",
            "unattended bag",
            "abandoned bag",
        ),
    ),
    (
        "unknown_object",
        (
            "unknown object",
            "unidentified object",
            "unclassified object",
            "unrecognized object",
        ),
    ),
    (
        "anomaly",
        (
            "anomaly",
            "anomalous region",
            "unknown anomaly",
            "visual anomaly",
        ),
    ),
    (
        "fod",
        (
            "fod",
            "debris",
            "foreign object",
            "foreign object debris",
            "loose object",
            "metal fragment",
            "metal object",
            "plastic object",
            "plastic bag",
        ),
    ),
    ("aircraft", ("aircraft", "airplane", "aeroplane", "plane", "jet", "helicopter")),
    ("person", ("person", "people", "worker", "staff", "pedestrian", "passenger", "crew")),
    (
        "ground_support_vehicle",
        (
            "ground support vehicle",
            "gse vehicle",
            "baggage tractor",
            "baggage tug",
            "pushback tug",
            "tow tractor",
            "fuel truck",
            "airport bus",
            "service truck",
        ),
    ),
    ("vehicle", ("vehicle", "truck", "car", "van", "bus", "tractor", "tug")),
    (
        "equipment",
        (
            "equipment",
            "ground support equipment",
            "baggage cart",
            "belt loader",
            "passenger stairs",
            "container dolly",
            "dolly",
            "tool",
            "hand tool",
            "cable",
            "hose",
            "ladder",
            "wheel chock",
            "chock",
            "safety barrier",
            "barrier",
            "pallet",
            "cargo container",
        ),
    ),
    ("cone", ("cone", "traffic cone", "safety cone")),
]

CONTEXT_RULES = {
    "Apron / Stand": {
        "aircraft": ("LOW", "Aircraft presence is normal in an apron or stand operation."),
        "person": ("LOW", "Personnel can be part of normal turnaround activity on the apron."),
        "ground_support_vehicle": ("LOW", "Ground-support vehicles are expected during apron operations."),
        "vehicle": ("LOW", "Vehicles can be normal in the apron context when operating correctly."),
        "equipment": ("LOW", "Ground equipment is normally present around an occupied stand."),
        "cone": ("LOW", "Safety cones are normally used to protect aircraft and work zones."),
        "fod": ("HIGH", "Foreign object debris can damage aircraft, engines, tyres, or personnel."),
        "wildlife": ("HIGH", "Wildlife near aircraft operations creates an immediate safety hazard."),
        "unattended_object": ("HIGH", "An unattended object requires prompt inspection and clearance."),
        "unknown_object": ("MEDIUM", "The object could not be classified and should be verified."),
        "anomaly": ("MEDIUM", "PatchCore detected a region that differs from the learned normal apron appearance."),
    },
    "Runway / Taxiway": {
        "aircraft": ("LOW", "Aircraft presence can be normal in the movement area."),
        "person": ("HIGH", "A person in a runway or taxiway context may indicate an incursion."),
        "ground_support_vehicle": ("HIGH", "A ground-support vehicle in the movement area requires authorization."),
        "vehicle": ("HIGH", "A vehicle in a runway or taxiway context may indicate an incursion."),
        "equipment": ("HIGH", "Ground equipment in the movement area can obstruct aircraft movement."),
        "cone": ("MEDIUM", "A cone in the movement area must be verified as authorized and correctly placed."),
        "fod": ("HIGH", "Foreign object debris in the movement area is an immediate operational hazard."),
        "wildlife": ("HIGH", "Wildlife in the movement area creates a strike and incursion risk."),
        "unattended_object": ("HIGH", "An unattended object in the movement area requires immediate inspection."),
        "unknown_object": ("HIGH", "An unclassified object in the movement area must be treated conservatively."),
        "anomaly": ("HIGH", "A visual anomaly in the runway or taxiway context requires immediate operational verification."),
    },
}


st.set_page_config(
    page_title="AI Airside Safety Analyst V2",
    page_icon="🛫",
    layout="wide",
)

st.title("AI Airside Safety Analyst V2")
st.caption("YOLOv8 + FOD-YOLO11 + YOLOE + Gemma4 + PatchCore + deterministic risk fusion")
st.info(
    "YOLOv8, the airport-specific FOD-YOLO11 detector, YOLOE, Gemma4, and PatchCore provide "
    "complementary visual evidence. Python fuses "
    "the sources, applies the operational context, and makes the final risk decision."
)


def check_ollama_connection() -> tuple[bool, str]:
    try:
        response = requests.get(OLLAMA_VERSION_URL, timeout=5)
        response.raise_for_status()
        version = response.json().get("version", "unknown")
        return True, f"Ollama is running. Version: {version}"
    except Exception as error:
        return False, f"Ollama connection failed: {error}"


@st.cache_resource(show_spinner="Loading YOLOv8s model...")
def load_yolo_model() -> YOLO:
    return YOLO("yolov8s.pt")


@st.cache_resource(show_spinner="Loading airport-specific FOD-YOLO11 model...")
def load_fod_model(checkpoint_version: float) -> YOLO:
    """Load the trained FOD-A checkpoint and refresh it when the file changes."""
    del checkpoint_version
    return YOLO(FOD_MODEL_PATH)


@st.cache_resource(show_spinner="Loading YOLOE open-vocabulary model...")
def load_yoloe_model(prompt_classes: tuple[str, ...]) -> YOLO:
    model = YOLO(YOLOE_MODEL_NAME)
    model.set_classes(list(prompt_classes))
    return model


@st.cache_resource(show_spinner="Loading PatchCore anomaly model...")
def load_patchcore_runtime(checkpoint_version: float) -> tuple[Patchcore, Engine]:
    """Create the PatchCore model and CPU inference engine.

    checkpoint_version is used only as a Streamlit cache key so that replacing
    the checkpoint automatically refreshes the cached runtime.
    """
    del checkpoint_version

    model = Patchcore(
        backbone="resnet18",
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=0.10,
        num_neighbors=5,
    )
    engine = Engine(
        default_root_dir=PATCHCORE_RESULTS_DIR,
        accelerator="cpu",
        devices=1,
        logger=False,
    )
    return model, engine


def tensor_like_to_numpy(value: Any) -> np.ndarray:
    if value is None:
        raise ValueError("PatchCore prediction output is missing.")

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()

    return np.asarray(value)


def prediction_scalar(value: Any) -> float:
    array = tensor_like_to_numpy(value).reshape(-1)
    if array.size == 0:
        raise ValueError("PatchCore scalar prediction is empty.")
    return float(array[0])


def extract_anomaly_map(value: Any) -> np.ndarray:
    array = tensor_like_to_numpy(value)

    while array.ndim > 2:
        array = array[0]

    if array.ndim != 2:
        raise ValueError(f"Unexpected PatchCore anomaly map shape: {array.shape}")

    return array.astype(np.float32)


def normalize_anomaly_map(anomaly_map: np.ndarray) -> np.ndarray:
    minimum = float(np.min(anomaly_map))
    maximum = float(np.max(anomaly_map))

    if maximum - minimum < 1e-8:
        return np.zeros_like(anomaly_map, dtype=np.float32)

    return (anomaly_map - minimum) / (maximum - minimum)


def create_anomaly_heatmap(normalized_map: np.ndarray) -> Image.Image:
    red = np.clip(normalized_map * 2.0, 0.0, 1.0)
    blue = np.clip((1.0 - normalized_map) * 2.0, 0.0, 1.0)
    green = 1.0 - np.abs(normalized_map - 0.5) * 2.0

    rgb = np.stack([red, green, blue], axis=-1)
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def anomaly_location_from_box(
    bounding_box: list[int] | None,
    image_size: tuple[int, int],
) -> str:
    if not bounding_box:
        return "See PatchCore anomaly heatmap"

    x1, y1, x2, y2 = bounding_box
    width, height = image_size
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    horizontal = (
        "left"
        if center_x < width / 3
        else "right"
        if center_x > 2 * width / 3
        else "center"
    )
    vertical = (
        "upper"
        if center_y < height / 3
        else "lower"
        if center_y > 2 * height / 3
        else "middle"
    )
    return f"{vertical} {horizontal} region"


def anomaly_box_from_map(
    normalized_map: np.ndarray,
    original_size: tuple[int, int],
    activation_threshold: float = 0.70,
) -> list[int] | None:
    active_pixels = np.argwhere(normalized_map >= activation_threshold)
    if active_pixels.size == 0:
        return None

    y_min, x_min = active_pixels.min(axis=0)
    y_max, x_max = active_pixels.max(axis=0)

    map_height, map_width = normalized_map.shape
    original_width, original_height = original_size

    x1 = int(round(x_min / map_width * original_width))
    y1 = int(round(y_min / map_height * original_height))
    x2 = int(round((x_max + 1) / map_width * original_width))
    y2 = int(round((y_max + 1) / map_height * original_height))

    return [
        max(0, x1),
        max(0, y1),
        min(original_width, x2),
        min(original_height, y2),
    ]


def run_patchcore_anomaly_detection(image: Image.Image) -> dict[str, Any]:
    if not PATCHCORE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"PatchCore checkpoint not found: {PATCHCORE_CHECKPOINT_PATH}"
        )

    PATCHCORE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False,
            dir=PROJECT_ROOT,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            image.save(temporary_file, format="JPEG", quality=95)

        dataset = PredictDataset(
            path=temporary_path,
            image_size=PATCHCORE_IMAGE_SIZE,
        )

        checkpoint_version = PATCHCORE_CHECKPOINT_PATH.stat().st_mtime
        patchcore_model, patchcore_engine = load_patchcore_runtime(checkpoint_version)

        predictions = patchcore_engine.predict(
            model=patchcore_model,
            dataset=dataset,
            ckpt_path=PATCHCORE_CHECKPOINT_PATH,
            return_predictions=True,
        )

        if not predictions:
            raise RuntimeError("PatchCore returned no predictions.")

        prediction = predictions[0]
        raw_anomaly_map = extract_anomaly_map(prediction.anomaly_map)
        normalized_map = normalize_anomaly_map(raw_anomaly_map)
        prediction_score = prediction_scalar(prediction.pred_score)
        prediction_label = int(round(prediction_scalar(prediction.pred_label)))
        is_anomalous = prediction_label == 1

        heatmap = create_anomaly_heatmap(normalized_map)
        heatmap_resized = heatmap.resize(image.size, Image.Resampling.BILINEAR)
        overlay = Image.blend(image.convert("RGB"), heatmap_resized, alpha=0.42)

        anomaly_box = (
            anomaly_box_from_map(normalized_map, image.size)
            if is_anomalous
            else None
        )

        if anomaly_box:
            drawing = ImageDraw.Draw(overlay)
            line_width = max(3, round(max(image.size) / 350))
            drawing.rectangle(anomaly_box, outline="red", width=line_width)
            drawing.text(
                (anomaly_box[0] + 4, max(0, anomaly_box[1] - 16)),
                "PatchCore anomaly",
                fill="red",
            )

        return {
            "enabled": True,
            "is_anomalous": is_anomalous,
            "prediction_label": "ANOMALOUS" if is_anomalous else "NORMAL",
            "prediction_score": round(prediction_score, 6),
            "anomaly_map_min": round(float(np.min(raw_anomaly_map)), 6),
            "anomaly_map_max": round(float(np.max(raw_anomaly_map)), 6),
            "heatmap_image": heatmap_resized,
            "overlay_image": overlay,
            "bounding_box_xyxy": anomaly_box,
            "location": anomaly_location_from_box(anomaly_box, image.size),
            "prototype_warning": (
                "Prototype checkpoint trained from augmented copies of one source image; "
                "the score is not production-calibrated."
            ),
        }
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def add_patchcore_evidence(
    fused_objects: list[dict[str, Any]],
    anomaly_result: dict[str, Any] | None,
    affects_risk: bool,
) -> list[dict[str, Any]]:
    enriched_objects = list(fused_objects)

    if (
        not anomaly_result
        or not anomaly_result.get("enabled")
        or not anomaly_result.get("is_anomalous")
        or not affects_risk
    ):
        return enriched_objects

    enriched_objects.append(
        {
            "object": "Unknown / anomalous region",
            "normalized_object": "anomaly",
            "count": 1,
            "location": anomaly_result.get(
                "location",
                "See PatchCore anomaly heatmap",
            ),
            "evidence_source": "PatchCore",
            "evidence_count": 1,
            "verification_status": "UNVERIFIED — prototype anomaly evidence",
            "risk_eligible": True,
            "vlm_labels": [],
            "yolo_labels": [],
            "fod_labels": [],
            "yoloe_labels": [],
            "max_yolo_confidence": None,
            "max_fod_confidence": None,
            "max_yoloe_confidence": None,
            "yolo_bounding_boxes": [],
            "fod_bounding_boxes": [],
            "yoloe_bounding_boxes": [],
            "visual_notes": [
                f"PatchCore score: {anomaly_result.get('prediction_score')}"
            ],
            "anomaly_score": anomaly_result.get("prediction_score"),
            "anomaly_bounding_box": anomaly_result.get("bounding_box_xyxy"),
        }
    )

    return sorted(
        enriched_objects,
        key=lambda item: (-item.get("evidence_count", 1), item["normalized_object"]),
    )


def calculate_box_overlap(
    first_box: list[float],
    second_box: list[float],
) -> tuple[float, float]:
    """Return IoU and intersection-over-smaller-box containment ratio."""
    first_x1, first_y1, first_x2, first_y2 = first_box
    second_x1, second_y1, second_x2, second_y2 = second_box

    intersection_x1 = max(first_x1, second_x1)
    intersection_y1 = max(first_y1, second_y1)
    intersection_x2 = min(first_x2, second_x2)
    intersection_y2 = min(first_y2, second_y2)

    intersection_width = max(0.0, intersection_x2 - intersection_x1)
    intersection_height = max(0.0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    first_area = max(0.0, first_x2 - first_x1) * max(0.0, first_y2 - first_y1)
    second_area = max(0.0, second_x2 - second_x1) * max(0.0, second_y2 - second_y1)

    union_area = first_area + second_area - intersection_area
    iou = intersection_area / union_area if union_area > 0 else 0.0

    smaller_area = min(first_area, second_area)
    containment = intersection_area / smaller_area if smaller_area > 0 else 0.0
    return iou, containment


def suppress_duplicate_yoloe_detections(
    detections: list[dict[str, Any]],
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Remove duplicate YOLOE boxes while preserving distinct nearby objects.

    Higher-confidence boxes are evaluated first. A lower-confidence box is removed
    only when it represents the same prompted label and substantially overlaps or is
    contained within an already retained box.
    """
    ordered_detections = sorted(
        detections,
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    )
    retained: list[dict[str, Any]] = []

    for candidate in ordered_detections:
        candidate_label = str(candidate.get("detected_object", "")).strip().lower()
        candidate_box = candidate.get("bounding_box_xyxy")

        if not isinstance(candidate_box, list) or len(candidate_box) != 4:
            retained.append(candidate)
            continue

        is_duplicate = False
        for existing in retained:
            existing_label = str(existing.get("detected_object", "")).strip().lower()
            existing_box = existing.get("bounding_box_xyxy")

            if candidate_label != existing_label:
                continue
            if not isinstance(existing_box, list) or len(existing_box) != 4:
                continue

            iou, containment = calculate_box_overlap(candidate_box, existing_box)
            if iou >= iou_threshold or containment >= containment_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            retained.append(candidate)

    return retained


def draw_filtered_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw only retained detections and return BGR data for Streamlit."""
    annotated = image.copy()
    drawing = ImageDraw.Draw(annotated)
    line_width = max(2, round(max(image.size) / 500))

    for detection in detections:
        box = detection.get("bounding_box_xyxy")
        if not isinstance(box, list) or len(box) != 4:
            continue

        x1, y1, x2, y2 = [int(round(value)) for value in box]
        label = str(detection.get("detected_object", "object"))
        confidence = float(detection.get("confidence", 0.0))
        caption = f"{label} {confidence:.2f}"

        drawing.rectangle((x1, y1, x2, y2), outline="red", width=line_width)

        try:
            text_box = drawing.textbbox((x1, y1), caption)
            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]
        except AttributeError:
            text_width = max(1, len(caption) * 7)
            text_height = 12

        label_top = max(0, y1 - text_height - 6)
        drawing.rectangle(
            (x1, label_top, x1 + text_width + 6, label_top + text_height + 6),
            fill="red",
        )
        drawing.text((x1 + 3, label_top + 3), caption, fill="white")

    rgb_array = np.array(annotated)
    return rgb_array[:, :, ::-1]


def run_detection_model(
    model: YOLO,
    image: Image.Image,
    confidence: float,
    detector_name: str,
    image_size: int = 640,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    results = model.predict(
        source=np.array(image),
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )

    if not results:
        raise ValueError(f"{detector_name} returned no prediction result.")

    result = results[0]
    detections: list[dict[str, Any]] = []

    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = str(result.names[class_id])
            detection_confidence = float(box.conf[0])
            coordinates = [round(float(value), 1) for value in box.xyxy[0].tolist()]

            detections.append(
                {
                    "detector": detector_name,
                    "detected_object": label,
                    "normalized_object": (
                        normalize_fod_label(label)
                        if detector_name == "FOD-YOLO11"
                        else normalize_object_label(label)
                    ),
                    "confidence": round(detection_confidence, 2),
                    "bounding_box_xyxy": coordinates,
                }
            )

    if detector_name == "YOLOE":
        detections = suppress_duplicate_yoloe_detections(detections)
        annotated_image = draw_filtered_detections(image, detections)
    else:
        annotated_image = result.plot()

    return annotated_image, detections


def resize_image_for_vlm(image: Image.Image, max_size: int = 1024) -> Image.Image:
    image_copy = image.copy()
    image_copy.thumbnail((max_size, max_size))
    return image_copy


def image_to_base64_jpeg(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("The VLM response did not contain a valid JSON object.")
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("The VLM response must be a JSON object.")
    return parsed


def object_pattern_matches(normalized_text: str, pattern: str) -> bool:
    """Match complete words or phrases instead of accidental substrings.

    Example: "car" must not match "cargo container" or "baggage cart".
    """
    expression = rf"(?<![a-z0-9]){re.escape(pattern)}(?![a-z0-9])"
    return re.search(expression, normalized_text) is not None


def normalize_object_label(label: str) -> str:
    normalized = re.sub(r"[^a-z0-9\s_-]", " ", str(label).lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()

    for canonical_label, patterns in OBJECT_PATTERNS:
        if any(object_pattern_matches(normalized, pattern) for pattern in patterns):
            return canonical_label
    return "unknown_object"


def normalize_yolo_label(label: str) -> str:
    clean_label = re.sub(r"\s+", " ", str(label).lower()).strip()
    return YOLO_OBJECT_MAP.get(clean_label, normalize_object_label(clean_label))


def normalize_fod_label(label: str) -> str:
    """Map every trained FOD-A class to the operational FOD risk group."""
    compact_label = re.sub(r"[^a-z0-9]", "", str(label).lower())
    return "fod" if compact_label in FOD_CLASS_NAMES else normalize_object_label(label)


def parse_prompt_classes(raw_text: str) -> list[str]:
    prompts: list[str] = []
    for item in raw_text.replace("\n", ",").split(","):
        prompt = re.sub(r"\s+", " ", item).strip().lower()
        if prompt and prompt not in prompts:
            prompts.append(prompt)
    return prompts


def fuse_detection_sources(
    scene_data: dict[str, Any],
    yolo_detections: list[dict[str, Any]],
    fod_detections: list[dict[str, Any]],
    yoloe_detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fuse YOLOv8, FOD-YOLO11, YOLOE, and Gemma4 evidence by object group.

    Counts from independent perception sources are not added together. The largest
    reported count is used to reduce double-counting of the same physical objects.
    """
    groups: dict[str, dict[str, Any]] = {}

    def get_group(normalized_label: str) -> dict[str, Any]:
        if normalized_label not in groups:
            groups[normalized_label] = {
                "normalized_object": normalized_label,
                "vlm_count": 0,
                "yolo_count": 0,
                "fod_count": 0,
                "yoloe_count": 0,
                "vlm_labels": [],
                "yolo_labels": [],
                "fod_labels": [],
                "yoloe_labels": [],
                "locations": [],
                "visual_notes": [],
                "yolo_confidences": [],
                "fod_confidences": [],
                "yoloe_confidences": [],
                "yolo_bounding_boxes": [],
                "fod_bounding_boxes": [],
                "yoloe_bounding_boxes": [],
            }
        return groups[normalized_label]

    for item in scene_data.get("visible_objects", []):
        normalized_label = item.get("normalized_label", "unknown_object")
        group = get_group(normalized_label)
        group["vlm_count"] += safe_positive_int(item.get("count", 1))

        label = str(item.get("label", "unknown object")).strip()
        if label and label not in group["vlm_labels"]:
            group["vlm_labels"].append(label)

        location = str(item.get("location", "")).strip()
        if location and location != "Not specified" and location not in group["locations"]:
            group["locations"].append(location)

        visual_notes = str(item.get("visual_notes", "")).strip()
        if visual_notes and visual_notes not in group["visual_notes"]:
            group["visual_notes"].append(visual_notes)

    for detection in yolo_detections:
        raw_label = str(detection.get("detected_object", "unknown object")).strip()
        normalized_label = normalize_yolo_label(raw_label)
        group = get_group(normalized_label)
        group["yolo_count"] += 1

        if raw_label and raw_label not in group["yolo_labels"]:
            group["yolo_labels"].append(raw_label)

        confidence = detection.get("confidence")
        if isinstance(confidence, (int, float)):
            group["yolo_confidences"].append(float(confidence))

        bounding_box = detection.get("bounding_box_xyxy")
        if isinstance(bounding_box, list) and len(bounding_box) == 4:
            group["yolo_bounding_boxes"].append(bounding_box)

    for detection in fod_detections:
        raw_label = str(detection.get("detected_object", "unknown object")).strip()
        normalized_label = normalize_fod_label(raw_label)
        group = get_group(normalized_label)
        group["fod_count"] += 1

        if raw_label and raw_label not in group["fod_labels"]:
            group["fod_labels"].append(raw_label)

        confidence = detection.get("confidence")
        if isinstance(confidence, (int, float)):
            group["fod_confidences"].append(float(confidence))

        bounding_box = detection.get("bounding_box_xyxy")
        if isinstance(bounding_box, list) and len(bounding_box) == 4:
            group["fod_bounding_boxes"].append(bounding_box)

    for detection in yoloe_detections:
        raw_label = str(detection.get("detected_object", "unknown object")).strip()
        normalized_label = normalize_object_label(raw_label)
        group = get_group(normalized_label)
        group["yoloe_count"] += 1

        if raw_label and raw_label not in group["yoloe_labels"]:
            group["yoloe_labels"].append(raw_label)

        confidence = detection.get("confidence")
        if isinstance(confidence, (int, float)):
            group["yoloe_confidences"].append(float(confidence))

        bounding_box = detection.get("bounding_box_xyxy")
        if isinstance(bounding_box, list) and len(bounding_box) == 4:
            group["yoloe_bounding_boxes"].append(bounding_box)

    fused_objects: list[dict[str, Any]] = []
    for normalized_label, group in groups.items():
        has_vlm = group["vlm_count"] > 0
        has_yolo = group["yolo_count"] > 0
        has_fod = group["fod_count"] > 0
        has_yoloe = group["yoloe_count"] > 0

        source_names: list[str] = []
        if has_yolo:
            source_names.append("YOLOv8")
        if has_fod:
            source_names.append("FOD-YOLO11")
        if has_yoloe:
            source_names.append("YOLOE")
        if has_vlm:
            source_names.append("Gemma4")
        evidence_source = " + ".join(source_names) if source_names else "No source"

        preferred_labels = (
            group["fod_labels"]
            or group["vlm_labels"]
            or group["yoloe_labels"]
            or group["yolo_labels"]
        )
        display_object = preferred_labels[0] if preferred_labels else normalized_label.replace("_", " ")
        estimated_count = max(
            group["vlm_count"],
            group["yolo_count"],
            group["fod_count"],
            group["yoloe_count"],
            1,
        )

        has_detector_box = has_yolo or has_fod or has_yoloe
        location = "; ".join(group["locations"]) if group["locations"] else (
            "See detector bounding boxes" if has_detector_box else "Not specified"
        )

        max_yolo_confidence = (
            round(max(group["yolo_confidences"]), 2)
            if group["yolo_confidences"]
            else None
        )
        max_fod_confidence = (
            round(max(group["fod_confidences"]), 2)
            if group["fod_confidences"]
            else None
        )
        max_yoloe_confidence = (
            round(max(group["yoloe_confidences"]), 2)
            if group["yoloe_confidences"]
            else None
        )
        evidence_count = sum((has_yolo, has_fod, has_yoloe, has_vlm))
        trusted_detector_backed = has_yolo or has_fod
        verification_status = (
            "VERIFIED"
            if trusted_detector_backed
            else "UNVERIFIED — auxiliary evidence only"
        )

        fused_objects.append(
            {
                "object": display_object,
                "normalized_object": normalized_label,
                "count": estimated_count,
                "location": location,
                "evidence_source": evidence_source,
                "evidence_count": evidence_count,
                "verification_status": verification_status,
                "risk_eligible": trusted_detector_backed,
                "vlm_labels": group["vlm_labels"],
                "yolo_labels": group["yolo_labels"],
                "fod_labels": group["fod_labels"],
                "yoloe_labels": group["yoloe_labels"],
                "max_yolo_confidence": max_yolo_confidence,
                "max_fod_confidence": max_fod_confidence,
                "max_yoloe_confidence": max_yoloe_confidence,
                "yolo_bounding_boxes": group["yolo_bounding_boxes"],
                "fod_bounding_boxes": group["fod_bounding_boxes"],
                "yoloe_bounding_boxes": group["yoloe_bounding_boxes"],
                "visual_notes": group["visual_notes"],
                "anomaly_score": None,
                "anomaly_bounding_box": None,
            }
        )

    return sorted(
        fused_objects,
        key=lambda item: (-item["evidence_count"], item["normalized_object"]),
    )


def build_fusion_table(fused_objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Object Group": item["object"],
            "Normalized Object": item["normalized_object"],
            "Estimated Count": item["count"],
            "Evidence Source": item["evidence_source"],
            "Verification": item.get("verification_status", "UNVERIFIED"),
            "Risk Eligible": item.get("risk_eligible", False),
            "Gemma4 Labels": ", ".join(item["vlm_labels"]) or "—",
            "YOLOv8 Labels": ", ".join(item["yolo_labels"]) or "—",
            "FOD-YOLO11 Labels": ", ".join(item.get("fod_labels", [])) or "—",
            "YOLOE Labels": ", ".join(item["yoloe_labels"]) or "—",
            "Max YOLOv8 Confidence": item["max_yolo_confidence"],
            "Max FOD-YOLO11 Confidence": item.get("max_fod_confidence"),
            "Max YOLOE Confidence": item["max_yoloe_confidence"],
            "PatchCore Score": item.get("anomaly_score"),
            "Location": item["location"],
        }
        for item in fused_objects
    ]


def safe_positive_int(value: Any, default: int = 1) -> int:
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default
    except (TypeError, ValueError):
        return default


def sanitize_scene_data(raw_data: dict[str, Any]) -> dict[str, Any]:
    raw_objects = raw_data.get("visible_objects", [])
    if not isinstance(raw_objects, list):
        raw_objects = []

    visible_objects: list[dict[str, Any]] = []
    for item in raw_objects:
        if isinstance(item, str):
            label = item.strip() or "unknown object"
            visible_objects.append(
                {
                    "label": label,
                    "normalized_label": normalize_object_label(label),
                    "count": 1,
                    "location": "Not specified",
                    "visual_notes": "",
                }
            )
            continue

        if not isinstance(item, dict):
            continue

        label = str(item.get("label", "unknown object")).strip() or "unknown object"
        visible_objects.append(
            {
                "label": label,
                "normalized_label": normalize_object_label(label),
                "count": safe_positive_int(item.get("count", 1)),
                "location": str(item.get("location", "Not specified")).strip() or "Not specified",
                "visual_notes": str(item.get("visual_notes", "")).strip(),
            }
        )

    uncertainties = raw_data.get("visual_uncertainties", [])
    if not isinstance(uncertainties, list):
        uncertainties = [str(uncertainties)] if uncertainties else []

    return {
        "scene_summary": str(raw_data.get("scene_summary", "No scene summary returned.")).strip(),
        "visible_objects": visible_objects,
        "environment_observations": [
            str(item).strip()
            for item in raw_data.get("environment_observations", [])
            if str(item).strip()
        ]
        if isinstance(raw_data.get("environment_observations", []), list)
        else [],
        "visual_uncertainties": [str(item).strip() for item in uncertainties if str(item).strip()],
    }


def analyze_scene_with_vlm(
    image: Image.Image,
    model_name: str,
    extra_context: str,
) -> tuple[dict[str, Any], str]:
    image_b64 = image_to_base64_jpeg(image)

    prompt = f"""
You are the visual perception component of an airport airside safety system.
Analyze exactly one attached airport image.

Extra camera or operational notes:
{extra_context.strip() if extra_context.strip() else "No extra notes."}

Your responsibility is ONLY scene understanding.
Do not assign a risk level.
Do not recommend an action.
Do not infer whether the image is apron, runway, or taxiway from the user selection.
Describe only visually supportable information.
Aircraft must be labelled as aircraft, never as FOD.
Use common operational labels such as aircraft, person, vehicle, ground support vehicle,
equipment, cone, wildlife, debris/FOD, or unattended object.

Return one valid JSON object with exactly this structure:
{{
  "scene_summary": "concise visual description",
  "visible_objects": [
    {{
      "label": "object name",
      "count": 1,
      "location": "approximate image location",
      "visual_notes": "relevant visible detail"
    }}
  ],
  "environment_observations": ["visible pavement, markings, weather, lighting, or activity"],
  "visual_uncertainties": ["only visually unclear points"]
}}

Rules:
- Return JSON only, with no markdown fences or commentary.
- Use an empty list when a field has no items.
- Do not invent objects that are not visible.
"""

    payload = {
        "model": model_name,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.0,
            "num_predict": 900,
        },
    }

    response = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=240)
    response.raise_for_status()

    response_data = response.json()
    raw_text = response_data.get("response", "")
    if not raw_text.strip():
        raise ValueError("Ollama returned an empty response.")

    parsed = extract_json_object(raw_text)
    return sanitize_scene_data(parsed), raw_text


def evaluate_risk(
    fused_objects: list[dict[str, Any]],
    operational_area: str,
    fod_detector_used: bool,
    patchcore_used: bool,
) -> dict[str, Any]:
    context_rules = CONTEXT_RULES[operational_area]
    findings: list[dict[str, Any]] = []
    unverified_observations: list[dict[str, Any]] = []

    for detected_object in fused_objects:
        normalized_label = detected_object["normalized_object"]
        if not detected_object.get("risk_eligible", False):
            unverified_observations.append(
                {
                    "object": detected_object["object"],
                    "normalized_object": normalized_label,
                    "count": detected_object["count"],
                    "location": detected_object["location"],
                    "evidence_source": detected_object["evidence_source"],
                    "verification_status": detected_object.get(
                        "verification_status",
                        "UNVERIFIED",
                    ),
                    "reason": (
                        "Auxiliary evidence was not corroborated by YOLOv8 or "
                        "FOD-YOLO11 and was excluded from the risk decision."
                    ),
                }
            )
            continue

        risk_level, reason = context_rules.get(
            normalized_label,
            context_rules["unknown_object"],
        )
        findings.append(
            {
                "object": detected_object["object"],
                "normalized_object": normalized_label,
                "count": detected_object["count"],
                "location": detected_object["location"],
                "evidence_source": detected_object["evidence_source"],
                "verification_status": detected_object.get(
                    "verification_status",
                    "VERIFIED",
                ),
                "max_yolo_confidence": detected_object["max_yolo_confidence"],
                "max_fod_confidence": detected_object.get("max_fod_confidence"),
                "max_yoloe_confidence": detected_object["max_yoloe_confidence"],
                "anomaly_score": detected_object.get("anomaly_score"),
                "risk_level": risk_level,
                "reason": reason,
            }
        )

    if findings:
        overall_risk = max(findings, key=lambda item: RISK_RANK[item["risk_level"]])["risk_level"]
    else:
        overall_risk = "MEDIUM"
        findings.append(
            {
                "object": "No actionable object identified",
                "normalized_object": "unknown_object",
                "count": 0,
                "location": "Not available",
                "evidence_source": "No verified detector evidence",
                "verification_status": "NO VERIFIED EVIDENCE",
                "max_yolo_confidence": None,
                "max_fod_confidence": None,
                "max_yoloe_confidence": None,
                "anomaly_score": None,
                "risk_level": "MEDIUM",
                "reason": "No trusted detector produced enough evidence for a confident safety decision.",
            }
        )

    high_labels = {
        item["normalized_object"]
        for item in findings
        if item["risk_level"] == "HIGH"
    }

    if high_labels.intersection({"fod", "unattended_object", "wildlife", "unknown_object", "anomaly"}):
        recommended_action = (
            "Protect the affected area and dispatch airside operations for immediate visual inspection and clearance."
        )
    elif high_labels.intersection({"person", "vehicle", "ground_support_vehicle", "equipment"}):
        recommended_action = (
            "Coordinate with the responsible airside control unit, verify authorization, and prevent conflicting movement until clear."
        )
    elif overall_risk == "MEDIUM":
        recommended_action = (
            "Request an operational verification of the detected object and continue only after its status is confirmed."
        )
    else:
        recommended_action = (
            "Continue normal operations while maintaining routine airside monitoring and standard safety procedures."
        )

    decision_sources = ["YOLOv8"]
    if fod_detector_used:
        decision_sources.append("FOD-YOLO11")
    if patchcore_used:
        decision_sources.append("PatchCore")

    return {
        "operational_area": operational_area,
        "overall_risk": overall_risk,
        "findings": findings,
        "unverified_observations": unverified_observations,
        "recommended_action": recommended_action,
        "decision_source": (
            f"{' + '.join(decision_sources)} Verified Evidence → "
            "Python Context and Rule Engine"
        ),
    }


def build_incident_report(
    scene_data: dict[str, Any],
    risk_result: dict[str, Any],
    fod_detections: list[dict[str, Any]],
    anomaly_result: dict[str, Any] | None,
    patchcore_affects_risk: bool,
) -> str:
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    risk_findings = "\n".join(
        (
            f"- {item['object']} x{item['count']} at {item['location']} "
            f"[{item['evidence_source']}]: {item['risk_level']} — {item['reason']}"
        )
        for item in risk_result["findings"]
    )
    unverified_items = risk_result.get("unverified_observations", [])
    if unverified_items:
        unverified_lines = "\n".join(
            f"- {item['object']} x{item['count']} [{item['evidence_source']}]: "
            f"{item['verification_status']} — excluded from risk"
            for item in unverified_items
        )
    else:
        unverified_lines = "None."

    if anomaly_result and anomaly_result.get("enabled"):
        anomaly_section = (
            "PatchCore Anomaly Analysis\n"
            f"Status: {anomaly_result.get('prediction_label', 'UNKNOWN')}\n"
            f"Score: {anomaly_result.get('prediction_score', 'Not available')}\n"
            f"Hotspot: {anomaly_result.get('location', 'Not available')}\n"
            f"Affects operational risk: {'YES' if patchcore_affects_risk else 'NO'}\n"
            f"Prototype limitation: {anomaly_result.get('prototype_warning', '')}\n"
        )
    else:
        anomaly_section = "PatchCore Anomaly Analysis\nDisabled for this analysis.\n"

    if fod_detections:
        fod_lines = "\n".join(
            f"- {item['detected_object']} at {item['confidence']:.2f} confidence "
            f"(box: {item['bounding_box_xyxy']})"
            for item in fod_detections
        )
        fod_section = f"Airport-Specific FOD Detection\n{fod_lines}\n"
    else:
        fod_section = "Airport-Specific FOD Detection\nNo FOD detected above the selected threshold.\n"

    limitations = scene_data["visual_uncertainties"]
    limitations_text = "; ".join(limitations) if limitations else "No explicit visual uncertainty reported by the VLM."

    return f"""AIRside AI Safety Assessment
Generated: {timestamp}
Operational Area: {risk_result['operational_area']}
Overall Risk: {risk_result['overall_risk']}
Decision Source: {risk_result['decision_source']}

Scene Summary
{scene_data['scene_summary']}

{fod_section}
{anomaly_section}
Rule Engine Findings
{risk_findings}

Unverified Auxiliary Observations
{unverified_lines}

Recommended Action
{risk_result['recommended_action']}

Visual Limitations
{limitations_text}
"""


def build_analysis_signature(
    image_bytes: bytes,
    model_name: str,
    operational_area: str,
    extra_context: str,
    confidence: float,
    fod_enabled: bool,
    fod_confidence: float,
    fod_checkpoint_version: float,
    yoloe_enabled: bool,
    yoloe_confidence: float,
    yoloe_prompts: list[str],
    patchcore_enabled: bool,
    patchcore_affects_risk: bool,
    patchcore_checkpoint_version: float,
) -> str:
    signature_input = (
        image_bytes
        + model_name.encode("utf-8")
        + operational_area.encode("utf-8")
        + extra_context.encode("utf-8")
        + f"{confidence:.2f}".encode("utf-8")
        + str(fod_enabled).encode("utf-8")
        + f"{fod_confidence:.2f}".encode("utf-8")
        + f"{fod_checkpoint_version:.6f}".encode("utf-8")
        + str(yoloe_enabled).encode("utf-8")
        + f"{yoloe_confidence:.2f}".encode("utf-8")
        + "|".join(yoloe_prompts).encode("utf-8")
        + str(patchcore_enabled).encode("utf-8")
        + str(patchcore_affects_risk).encode("utf-8")
        + f"{patchcore_checkpoint_version:.6f}".encode("utf-8")
    )
    return hashlib.sha256(signature_input).hexdigest()


ollama_ok, ollama_message = check_ollama_connection()
if ollama_ok:
    st.success(ollama_message)
else:
    st.error(ollama_message)
    st.stop()

try:
    yolo_model = load_yolo_model()
except Exception as error:
    st.error("YOLOv8s model could not be loaded.")
    st.exception(error)
    st.stop()

model_name = st.text_input("Ollama model name", value=DEFAULT_MODEL)
operational_area = st.radio(
    "Select operational area",
    options=["Apron / Stand", "Runway / Taxiway"],
    index=0,
    horizontal=True,
)

confidence = st.slider(
    "YOLOv8 detection confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
)

fod_checkpoint_available = FOD_MODEL_PATH.exists()
with st.expander("Airport-specific FOD-YOLO11 detector", expanded=True):
    fod_enabled = st.checkbox(
        "Enable trained FOD-A object detection",
        value=fod_checkpoint_available,
        disabled=not fod_checkpoint_available,
    )
    fod_confidence = st.slider(
        "FOD-YOLO11 confidence threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.40,
        step=0.05,
        disabled=not fod_enabled,
    )

    if fod_checkpoint_available:
        st.success(f"FOD checkpoint found: {FOD_MODEL_PATH.name}")
    else:
        st.error(f"FOD checkpoint not found: {FOD_MODEL_PATH}")

    st.caption(
        "Trained on FOD-A with 31 airport-debris classes. Benchmark performance does not "
        "replace validation on the target airport camera and operating conditions."
    )

fod_checkpoint_version = (
    FOD_MODEL_PATH.stat().st_mtime if fod_checkpoint_available else 0.0
)

with st.expander("YOLOE open-vocabulary watchlist", expanded=True):
    yoloe_enabled = st.checkbox(
        "Enable YOLOE open-vocabulary detection",
        value=True,
    )
    yoloe_confidence = st.slider(
        "YOLOE confidence threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.35,
        step=0.05,
        disabled=not yoloe_enabled,
    )
    yoloe_prompt_text = st.text_area(
        "Objects to search for",
        value=", ".join(DEFAULT_YOLOE_PROMPTS),
        height=120,
        disabled=not yoloe_enabled,
        help="YOLOE searches for these text-prompted classes without project-specific fine-tuning.",
    )

yoloe_prompts = parse_prompt_classes(yoloe_prompt_text) if yoloe_enabled else []
if yoloe_enabled and not yoloe_prompts:
    st.error("Add at least one YOLOE object prompt or disable YOLOE.")
    st.stop()

patchcore_checkpoint_available = PATCHCORE_CHECKPOINT_PATH.exists()
with st.expander("PatchCore anomaly detection — prototype", expanded=True):
    patchcore_enabled = st.checkbox(
        "Enable PatchCore anomaly detection",
        value=patchcore_checkpoint_available,
        disabled=not patchcore_checkpoint_available,
    )
    patchcore_affects_risk = st.checkbox(
        "Allow PatchCore anomaly evidence to affect final risk",
        value=False,
        disabled=not patchcore_enabled,
    )

    if patchcore_checkpoint_available:
        st.success(
            f"PatchCore checkpoint found: {PATCHCORE_CHECKPOINT_PATH.name}"
        )
    else:
        st.error(
            f"PatchCore checkpoint not found: {PATCHCORE_CHECKPOINT_PATH}"
        )

    st.warning(
        "Prototype limitation: this checkpoint was trained from augmented copies of one "
        "normal image. It validates the technical pipeline, but its anomaly scores are "
        "not reliable enough for production decisions."
    )

patchcore_checkpoint_version = (
    PATCHCORE_CHECKPOINT_PATH.stat().st_mtime
    if patchcore_checkpoint_available
    else 0.0
)

st.caption(
    "YOLOE expands the searchable object vocabulary. Generic unknown-object prompts are an "
    "additional safety signal, but they are not a replacement for a trained anomaly detector."
)
st.caption(
    f"YOLOE inference resolution: {YOLOE_IMAGE_SIZE}px. Higher resolution can improve small-object "
    "detection, but CPU analysis will take longer."
)
st.caption(
    "YOLOE duplicate suppression is active: strongly overlapping or nested boxes with the same "
    "label are reduced to the highest-confidence detection."
)
st.caption(
    "The selected operational area is not sent to Gemma4. Python applies it after perception fusion."
)
st.caption(
    "Trust policy: YOLOE- or Gemma4-only observations are marked UNVERIFIED and excluded "
    "from operational risk. PatchCore affects risk only when explicitly enabled."
)

extra_context = st.text_area(
    "Optional camera notes",
    placeholder="Example: Gate 204 fixed camera during normal turnaround operation.",
    height=80,
)

uploaded_file = st.file_uploader(
    "Upload apron / runway image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is None:
    st.info("Upload an image to start the V2 analysis.")
    st.stop()

image_bytes = uploaded_file.getvalue()
current_signature = build_analysis_signature(
    image_bytes=image_bytes,
    model_name=model_name,
    operational_area=operational_area,
    extra_context=extra_context,
    confidence=confidence,
    fod_enabled=fod_enabled,
    fod_confidence=fod_confidence,
    fod_checkpoint_version=fod_checkpoint_version,
    yoloe_enabled=yoloe_enabled,
    yoloe_confidence=yoloe_confidence,
    yoloe_prompts=yoloe_prompts,
    patchcore_enabled=patchcore_enabled,
    patchcore_affects_risk=patchcore_affects_risk,
    patchcore_checkpoint_version=patchcore_checkpoint_version,
)

try:
    original_image = Image.open(BytesIO(image_bytes))
    original_image = ImageOps.exif_transpose(original_image)
    original_image = original_image.convert("RGB")
    vlm_image = resize_image_for_vlm(original_image, max_size=1024)
except Exception as error:
    st.error("Image could not be opened.")
    st.exception(error)
    st.stop()

st.subheader("Input Image")
st.image(original_image, width="stretch")
st.caption(
    f"Original size: {original_image.size[0]} x {original_image.size[1]} | "
    f"VLM input size: {vlm_image.size[0]} x {vlm_image.size[1]}"
)

analyze_button = st.button("Analyze with Hybrid V2 Architecture", type="primary")

if analyze_button:
    with st.spinner(
        "YOLOv8, FOD-YOLO11, and YOLOE are detecting objects; Gemma4 is reading the scene; "
        "PatchCore is checking anomalies; Python is fusing evidence and calculating risk..."
    ):
        try:
            annotated_image, yolo_detections = run_detection_model(
                model=yolo_model,
                image=original_image,
                confidence=confidence,
                detector_name="YOLOv8",
                image_size=640,
            )

            fod_annotated_image = None
            fod_detections: list[dict[str, Any]] = []
            if fod_enabled:
                fod_model = load_fod_model(fod_checkpoint_version)
                fod_annotated_image, fod_detections = run_detection_model(
                    model=fod_model,
                    image=original_image,
                    confidence=fod_confidence,
                    detector_name="FOD-YOLO11",
                    image_size=FOD_IMAGE_SIZE,
                )

            yoloe_annotated_image = None
            yoloe_detections: list[dict[str, Any]] = []
            if yoloe_enabled:
                yoloe_model = load_yoloe_model(tuple(yoloe_prompts))
                yoloe_annotated_image, yoloe_detections = run_detection_model(
                    model=yoloe_model,
                    image=original_image,
                    confidence=yoloe_confidence,
                    detector_name="YOLOE",
                    image_size=YOLOE_IMAGE_SIZE,
                )

            anomaly_result: dict[str, Any] | None = None
            if patchcore_enabled:
                anomaly_result = run_patchcore_anomaly_detection(original_image)

            scene_data, raw_vlm_response = analyze_scene_with_vlm(
                image=vlm_image,
                model_name=model_name,
                extra_context=extra_context,
            )
            fused_objects = fuse_detection_sources(
                scene_data,
                yolo_detections,
                fod_detections,
                yoloe_detections,
            )
            fused_objects = add_patchcore_evidence(
                fused_objects,
                anomaly_result,
                patchcore_affects_risk,
            )
            risk_result = evaluate_risk(
                fused_objects,
                operational_area,
                fod_enabled,
                patchcore_affects_risk,
            )
            report = build_incident_report(
                scene_data,
                risk_result,
                fod_detections,
                anomaly_result,
                patchcore_affects_risk,
            )

            st.session_state["vlm_v2_result"] = {
                "signature": current_signature,
                "scene_data": scene_data,
                "fused_objects": fused_objects,
                "risk_result": risk_result,
                "report": report,
                "raw_vlm_response": raw_vlm_response,
                "annotated_image": annotated_image,
                "yolo_detections": yolo_detections,
                "fod_enabled": fod_enabled,
                "fod_confidence": fod_confidence,
                "fod_annotated_image": fod_annotated_image,
                "fod_detections": fod_detections,
                "yoloe_enabled": yoloe_enabled,
                "yoloe_prompts": yoloe_prompts,
                "yoloe_annotated_image": yoloe_annotated_image,
                "yoloe_detections": yoloe_detections,
                "patchcore_enabled": patchcore_enabled,
                "patchcore_affects_risk": patchcore_affects_risk,
                "anomaly_result": anomaly_result,
            }
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to Ollama. Make sure Ollama is running.")
        except requests.exceptions.Timeout:
            st.error("VLM analysis timed out. Try again or use a smaller image.")
        except requests.exceptions.HTTPError as error:
            st.error("Ollama returned an HTTP error.")
            st.exception(error)
        except (json.JSONDecodeError, ValueError) as error:
            st.error("The hybrid analysis did not return usable data.")
            st.exception(error)
        except Exception as error:
            st.error("Hybrid V2 analysis failed.")
            st.exception(error)


stored_result = st.session_state.get("vlm_v2_result")

if stored_result and stored_result["signature"] == current_signature:
    scene_data = stored_result["scene_data"]
    fused_objects = stored_result["fused_objects"]
    risk_result = stored_result["risk_result"]

    st.divider()
    st.subheader("Visual Detection Layers")

    visual_layer_count = 2
    if stored_result.get("fod_enabled"):
        visual_layer_count += 1
    if stored_result["yoloe_enabled"]:
        visual_layer_count += 1
    if stored_result.get("patchcore_enabled"):
        visual_layer_count += 1

    visual_columns = st.columns(visual_layer_count)
    visual_index = 0

    with visual_columns[visual_index]:
        st.markdown("**Original Image**")
        st.image(original_image, width="stretch")
    visual_index += 1

    with visual_columns[visual_index]:
        st.markdown("**YOLOv8 Detection**")
        st.image(
            stored_result["annotated_image"],
            channels="BGR",
            width="stretch",
        )
    visual_index += 1

    if stored_result.get("fod_enabled"):
        with visual_columns[visual_index]:
            st.markdown("**Airport-Specific FOD-YOLO11**")
            st.image(
                stored_result["fod_annotated_image"],
                channels="BGR",
                width="stretch",
            )
        visual_index += 1

    if stored_result["yoloe_enabled"]:
        with visual_columns[visual_index]:
            st.markdown("**YOLOE Open-Vocabulary Detection**")
            st.image(
                stored_result["yoloe_annotated_image"],
                channels="BGR",
                width="stretch",
            )
        visual_index += 1

    if stored_result.get("patchcore_enabled"):
        anomaly_result = stored_result.get("anomaly_result")
        with visual_columns[visual_index]:
            st.markdown("**PatchCore Anomaly Heatmap**")
            if anomaly_result:
                st.image(
                    anomaly_result["heatmap_image"],
                    width="stretch",
                )
            else:
                st.info("No PatchCore result returned.")

    detection_tabs = st.tabs(
        [
            "YOLOv8 detections",
            "FOD-YOLO11 detections",
            "YOLOE detections",
            "PatchCore anomaly",
        ]
    )
    with detection_tabs[0]:
        if stored_result["yolo_detections"]:
            st.dataframe(
                stored_result["yolo_detections"],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("YOLOv8 detected no objects above the selected confidence threshold.")

    with detection_tabs[1]:
        if not stored_result.get("fod_enabled"):
            st.info("FOD-YOLO11 was disabled for this analysis.")
        elif stored_result.get("fod_detections"):
            st.dataframe(
                stored_result["fod_detections"],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("FOD-YOLO11 detected no debris above the selected confidence threshold.")

    with detection_tabs[2]:
        if not stored_result["yoloe_enabled"]:
            st.info("YOLOE was disabled for this analysis.")
        elif stored_result["yoloe_detections"]:
            st.dataframe(
                stored_result["yoloe_detections"],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("YOLOE detected no prompted objects above the selected confidence threshold.")

    with detection_tabs[3]:
        anomaly_result = stored_result.get("anomaly_result")
        if not stored_result.get("patchcore_enabled"):
            st.info("PatchCore was disabled for this analysis.")
        elif anomaly_result:
            anomaly_status_data = {
                "Status": anomaly_result["prediction_label"],
                "Score": anomaly_result["prediction_score"],
                "Hotspot": anomaly_result["location"],
                "Bounding Box": anomaly_result["bounding_box_xyxy"],
                "Affects Risk": stored_result.get("patchcore_affects_risk", False),
            }
            st.json(anomaly_status_data)

            overlay_column, heatmap_column = st.columns(2)
            with overlay_column:
                st.markdown("**Anomaly Overlay**")
                st.image(anomaly_result["overlay_image"], width="stretch")
            with heatmap_column:
                st.markdown("**Anomaly Heatmap**")
                st.image(anomaly_result["heatmap_image"], width="stretch")

            st.warning(anomaly_result["prototype_warning"])
        else:
            st.warning("PatchCore did not return a usable anomaly result.")

    metric_1, metric_2, metric_3, metric_4, metric_5, metric_6 = st.columns(6)
    metric_1.metric("Operational Context", risk_result["operational_area"])
    metric_2.metric("Final Risk", risk_result["overall_risk"])
    metric_3.metric("FOD Detections", len(stored_result.get("fod_detections", [])))
    metric_4.metric("YOLOE Detections", len(stored_result["yoloe_detections"]))
    anomaly_result = stored_result.get("anomaly_result")
    patchcore_status = (
        (
            anomaly_result["prediction_label"]
            if stored_result.get("patchcore_affects_risk")
            else f"{anomaly_result['prediction_label']} (visual only)"
        )
        if anomaly_result
        else "Disabled"
    )
    metric_5.metric("PatchCore", patchcore_status)
    metric_6.metric("Fused Object Groups", len(fused_objects))

    st.subheader("1. Gemma4 Scene Understanding — Auxiliary Evidence")
    st.caption("Gemma4-only observations are unverified and do not affect operational risk.")
    st.write(scene_data["scene_summary"])

    if scene_data["visible_objects"]:
        st.dataframe(scene_data["visible_objects"], width="stretch", hide_index=True)
    else:
        st.warning("Gemma4 returned no structured visible objects.")

    if scene_data["environment_observations"]:
        st.markdown("**Environment observations**")
        for observation in scene_data["environment_observations"]:
            st.write(f"- {observation}")

    st.subheader("2. YOLOv8 + FOD-YOLO11 + YOLOE + Gemma4 + PatchCore Evidence Fusion")
    if fused_objects:
        st.dataframe(
            build_fusion_table(fused_objects),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("The perception layers produced no usable object evidence.")

    st.subheader("3. Python Context and Rule Engine")
    st.dataframe(risk_result["findings"], width="stretch", hide_index=True)

    if risk_result.get("unverified_observations"):
        with st.expander("Unverified auxiliary observations — excluded from risk"):
            st.dataframe(
                risk_result["unverified_observations"],
                width="stretch",
                hide_index=True,
            )

    if risk_result["overall_risk"] == "HIGH":
        st.error(f"Final Risk: {risk_result['overall_risk']}")
    elif risk_result["overall_risk"] == "MEDIUM":
        st.warning(f"Final Risk: {risk_result['overall_risk']}")
    else:
        st.success(f"Final Risk: {risk_result['overall_risk']}")

    st.markdown(f"**Recommended action:** {risk_result['recommended_action']}")

    st.subheader("4. Incident Report")
    st.code(stored_result["report"], language="text")

    export_payload = {
        "yolov8_detections": stored_result["yolo_detections"],
        "fod_detector_enabled": stored_result.get("fod_enabled"),
        "fod_detector_confidence": stored_result.get("fod_confidence"),
        "fod_detector_model": FOD_MODEL_PATH.name,
        "fod_yolo11_detections": stored_result.get("fod_detections", []),
        "yoloe_enabled": stored_result["yoloe_enabled"],
        "yoloe_prompts": stored_result["yoloe_prompts"],
        "yoloe_detections": stored_result["yoloe_detections"],
        "patchcore_enabled": stored_result.get("patchcore_enabled"),
        "patchcore_affects_risk": stored_result.get("patchcore_affects_risk"),
        "patchcore_anomaly": {
            key: value
            for key, value in (stored_result.get("anomaly_result") or {}).items()
            if key not in {"heatmap_image", "overlay_image"}
        },
        "scene_understanding": scene_data,
        "fused_object_evidence": fused_objects,
        "risk_assessment": risk_result,
    }

    download_json_column, download_text_column = st.columns(2)
    with download_json_column:
        st.download_button(
            "Download Structured Analysis JSON",
            data=json.dumps(export_payload, indent=2, ensure_ascii=False),
            file_name="airside_v2_hybrid_analysis.json",
            mime="application/json",
            width="stretch",
        )
    with download_text_column:
        st.download_button(
            "Download Incident Report TXT",
            data=stored_result["report"],
            file_name="airside_v2_yoloe_incident_report.txt",
            mime="text/plain",
            width="stretch",
        )

    with st.expander("Technical details: raw Gemma4 JSON response"):
        st.code(stored_result["raw_vlm_response"], language="json")
elif stored_result:
    st.info("The image, model, context, prompts, PatchCore settings, or notes changed. Run the analysis again to avoid stale results.")


st.divider()
st.subheader("V2 Decision Flow")
st.markdown(
    "**Image → YOLOv8 known-object detection + airport-specific FOD-YOLO11 + "
    "YOLOE open-vocabulary watchlist + Gemma4 scene JSON + PatchCore anomaly heatmap → "
    "Evidence fusion → Object normalization → "
    "Operational context rules → Final risk → Incident report**"
)
