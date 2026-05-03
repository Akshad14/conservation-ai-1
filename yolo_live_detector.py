import logging
import threading

logger = logging.getLogger(__name__)

MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.35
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
}

_model = None
_load_error = None
_loading = False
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


def detect_objects(frame, confidence_threshold=CONFIDENCE_THRESHOLD, block=True):
    """Detect multiple animals/people in one frame with YOLO."""
    model = get_model(block=block)
    if model is None:
        if not block:
            start_background_load()
        return []

    results = model.predict(frame, conf=confidence_threshold, verbose=False)
    detections = []

    for result in results:
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls[0])
            raw_label = names.get(class_id, str(class_id))
            if raw_label not in TARGET_CLASSES:
                continue

            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            confidence = float(box.conf[0])
            species = TARGET_CLASSES[raw_label]

            detections.append({
                "species": species,
                "raw_label": raw_label,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "model": "YOLOv8"
            })

    return sorted(detections, key=lambda item: item["confidence"], reverse=True)
