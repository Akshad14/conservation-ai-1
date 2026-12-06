import logging
import os
import threading
import utils

logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv("YOLO_LIVE_MODEL", "yolov8s.pt")
CONFIDENCE_THRESHOLD = 0.55
INFERENCE_IMAGE_SIZE = 640
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 12
TARGET_CLASSES = {
    "person": "Human",
    "cat": "Cat",
    "dog": "Dog",
    "bird": "Bird",
    "horse": "Horse",
    "sheep": "Sheep",
    "cow": "Cow",
    "elephant": "Elephant",
    "bear": "Bear",
    "zebra": "Zebra",
    "giraffe": "Giraffe",
    # Only used when YOLO_LIVE_MODEL points to a custom model that has this class.
    "tiger": "Tiger"
}
for species in utils.load_all_species_data().values():
    species_name = species.get("name")
    if species_name:
        TARGET_CLASSES[species_name] = species_name
        TARGET_CLASSES[species_name.replace(" ", "")] = species_name
        TARGET_CLASSES[species_name.lower()] = species_name

_model = None
_load_error = None
_loading = False
_target_class_ids = None
_model_lock = threading.Lock()


def is_available():
    return get_model() is not None


def get_model(block=True):
    """Load YOLO lazily so the app can still run before dependencies are installed."""
    global _model, _load_error, _loading

    if _model is not None:
        return _model
    if _load_error is not None:
        return None
    if _loading and not block:
        return None

    with _model_lock:
        if _model is not None:
            return _model
        if _load_error is not None:
            return None
        if _loading and not block:
            return None

        _loading = True
        try:
            from ultralytics import YOLO

            _model = YOLO(MODEL_PATH)
            _warmup_model(_model)
            logger.info("YOLO object detector loaded successfully")
            return _model
        except Exception as exc:
            _load_error = str(exc)
            logger.warning("YOLO object detector unavailable: %s", _load_error)
            return None
        finally:
            _loading = False


def start_background_load():
    """Warm up YOLO without blocking the camera stream startup."""
    global _loading

    if _model is not None or _load_error is not None or _loading:
        return
    _loading = True

    def load_model():
        get_model(block=True)

    thread = threading.Thread(target=load_model, name="yolo-model-loader", daemon=True)
    thread.start()


def is_loading():
    return _loading


def get_load_error():
    return _load_error


def _get_target_class_ids(model):
    """Return YOLO class ids for the labels this app cares about."""
    global _target_class_ids

    if _target_class_ids is not None:
        return _target_class_ids

    names = getattr(model, "names", {}) or {}
    if isinstance(names, list):
        names = dict(enumerate(names))
    _target_class_ids = [
        class_id
        for class_id, label in names.items()
        if label in TARGET_CLASSES
    ]
    if not _target_class_ids:
        logger.warning("No matching target classes found in YOLO model: %s", names)
    return _target_class_ids


def _warmup_model(model):
    """Run one tiny prediction so the first real camera detection is faster."""
    try:
        import numpy as np

        warmup_frame = np.zeros((INFERENCE_IMAGE_SIZE, INFERENCE_IMAGE_SIZE, 3), dtype=np.uint8)
        model.predict(
            warmup_frame,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=INFERENCE_IMAGE_SIZE,
            classes=_get_target_class_ids(model),
            iou=IOU_THRESHOLD,
            max_det=MAX_DETECTIONS,
            verbose=False,
        )
    except Exception as exc:
        logger.debug("YOLO warmup skipped: %s", exc)


def detect_objects(frame, confidence_threshold=CONFIDENCE_THRESHOLD, block=True):
    """Detect multiple animals/people in one frame with YOLO."""
    model = get_model(block=block)
    if model is None:
        if not block:
            start_background_load()
        return []

    results = model.predict(
        frame,
        conf=confidence_threshold,
        imgsz=INFERENCE_IMAGE_SIZE,
        classes=_get_target_class_ids(model),
        iou=IOU_THRESHOLD,
        max_det=MAX_DETECTIONS,
        verbose=False,
    )
    detections = []

    for result in results:
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls[0])
            raw_label = names.get(class_id, str(class_id))
            species = TARGET_CLASSES.get(raw_label)
            if species is None:
                species = TARGET_CLASSES.get(utils.normalize_species_name(raw_label))
            if species is None:
                continue

            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            confidence = float(box.conf[0])

            detections.append({
                "species": species,
                "raw_label": raw_label,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "model": "YOLOv8"
            })

    return sorted(detections, key=lambda item: item["confidence"], reverse=True)
