import cv2
import math
import numpy as np
import os
from datetime import datetime
from new_image_detector import analyze_image, initialize_detector
import yolo_live_detector

# Camera index (0 is default USB camera)
CAMERA_INDEX = 0
FRAME_SKIP = 12  # Process fewer frames so camera preview stays responsive
CONFIDENCE_THRESHOLD = 0.7  # Adjust as needed
OBJECT_DETECTION_CONFIDENCE_THRESHOLD = 0.35
CUSTOM_SPECIES_CONFIDENCE_THRESHOLD = 0.60
HUMAN_ANIMAL_ALERT_DISTANCE_METERS = 20.0
USE_OBJECT_DETECTOR = True
USE_IMAGE_CLASSIFIER_FALLBACK = False
ENABLE_SPECIES_REFINEMENT = False
PRINT_EVERY_FRAME = True  # Helpful while testing live camera behavior
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 24

# Approximate animal size in pixels for 20m (needs calibration)
MIN_ANIMAL_SIZE = 50  # Placeholder, adjust after testing
LATEST_DETECTION = None
CAMERA_HORIZONTAL_FOV_DEGREES = 60
DEFAULT_OBJECT_WIDTH_METERS = 0.45
SPECIES_WIDTH_METERS = {
    'Human': 0.45,
    'Dog': 0.55,
    'Cat': 0.30,
    'Bird': 0.20,
    'Horse': 1.60,
    'Sheep': 0.70,
    'Cow': 1.60,
    'Elephant': 3.00,
    'Bear': 1.00,
    'Zebra': 1.40,
    'Giraffe': 1.20,
    'DomesticCat': 0.30,
    'Tiger': 0.90,
    'Vaquita': 1.50,
    'AmurLeopard': 0.75,
    'GrayWolf': 0.70,
    'JavanRhino': 1.50,
    'NorthernWhiteRhino': 1.80,
    'SumatranOrangutan': 0.65,
}
CUSTOM_SPECIES_LABELS = {
    'AmurLeopard',
    'Animal',
    'Cat',
    'Dog',
    'DomesticCat',
    'GrayWolf',
    'Human',
    'JavanRhino',
    'NorthernWhiteRhino',
    'SumatranOrangutan',
    'Tiger',
    'Vaquita',
}
YOLO_LABELS_TO_REFINE = {
    'bird',
    'cat',
    'dog',
    'horse',
    'sheep',
    'cow',
    'elephant',
    'bear',
    'zebra',
    'giraffe',
}


def is_human_detection(detection):
    """Return True when a detection represents a person."""
    return detection.get('species') == 'Human' or detection.get('raw_label') == 'person'


def bbox_center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def estimate_lateral_offset_meters(frame_width, bbox, distance_m):
    if distance_m is None:
        return None

    center_x, _ = bbox_center(bbox)
    normalized_x = (center_x - (frame_width / 2)) / (frame_width / 2)
    half_fov_radians = math.radians(CAMERA_HORIZONTAL_FOV_DEGREES / 2)
    return math.tan(normalized_x * half_fov_radians) * distance_m


def estimate_detection_separation_meters(frame, first_detection, second_detection):
    """Approximate real-world separation between two detections in one frame."""
    frame_width = frame.shape[1]
    first_distance = first_detection.get('distance_m')
    second_distance = second_detection.get('distance_m')

    first_x_m = estimate_lateral_offset_meters(frame_width, first_detection['bbox'], first_distance)
    second_x_m = estimate_lateral_offset_meters(frame_width, second_detection['bbox'], second_distance)

    if first_x_m is not None and second_x_m is not None:
        depth_delta = first_distance - second_distance
        lateral_delta = first_x_m - second_x_m
        return round(math.sqrt((depth_delta ** 2) + (lateral_delta ** 2)), 2), 'camera distance estimate'

    first_center = bbox_center(first_detection['bbox'])
    second_center = bbox_center(second_detection['bbox'])
    pixel_gap = math.sqrt(
        ((first_center[0] - second_center[0]) ** 2)
        + ((first_center[1] - second_center[1]) ** 2)
    )
    normalized_gap = pixel_gap / max(1, frame_width)
    return round(normalized_gap * 30, 2), 'screen proximity fallback'


def build_human_animal_alert(frame, detections):
    humans = [detection for detection in detections if is_human_detection(detection)]
    animals = [detection for detection in detections if not is_human_detection(detection)]

    if not humans or not animals:
        return {
            'active': False,
            'message': 'No human-animal proximity risk detected.',
            'threshold_m': HUMAN_ANIMAL_ALERT_DISTANCE_METERS,
            'nearest_pair': None,
            'human_count': len(humans),
            'animal_count': len(animals),
        }

    nearest_pair = None
    for human in humans:
        for animal in animals:
            separation_m, method = estimate_detection_separation_meters(frame, human, animal)
            if nearest_pair is None or separation_m < nearest_pair['separation_m']:
                nearest_pair = {
                    'human': human,
                    'animal': animal,
                    'separation_m': separation_m,
                    'method': method,
                }

    active = nearest_pair['separation_m'] <= HUMAN_ANIMAL_ALERT_DISTANCE_METERS
    animal = nearest_pair['animal']
    message = (
        f"Alert: {animal['species']} is about {nearest_pair['separation_m']:.2f}m "
        "from the nearest human."
        if active
        else (
            f"Nearest animal-human distance is {nearest_pair['separation_m']:.2f}m."
        )
    )

    return {
        'active': active,
        'message': message,
        'threshold_m': HUMAN_ANIMAL_ALERT_DISTANCE_METERS,
        'nearest_pair': {
            'animal_species': animal['species'],
            'animal_confidence': animal.get('confidence'),
            'human_confidence': nearest_pair['human'].get('confidence'),
            'separation_m': nearest_pair['separation_m'],
            'method': nearest_pair['method'],
            'animal_bbox': animal.get('bbox'),
            'human_bbox': nearest_pair['human'].get('bbox'),
        },
        'human_count': len(humans),
        'animal_count': len(animals),
    }


def estimate_distance(bbox_height, frame_height):
    # Placeholder: Estimate distance based on bounding box size
    # You can calibrate this function with real data
    # For now, assume linear relation (needs improvement)
    if bbox_height == 0:
        return float('inf')
    # Example: If animal fills 1/4 of frame, it's close; if 1/20, it's far
    ratio = bbox_height / frame_height
    # Assume 1.0 ratio = 1m, 0.05 ratio = 20m (tune as needed)
    distance = 1 / ratio if ratio > 0 else float('inf')
    return distance


def estimate_subject_bbox(frame):
    """Estimate the main visible subject box from edges and color contrast."""
    height, width = frame.shape[:2]
    resized = cv2.resize(frame, (width, height))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    saturation_mask = cv2.threshold(hsv[:, :, 1], 45, 255, cv2.THRESH_BINARY)[1]
    value_mask = cv2.inRange(hsv[:, :, 2], 35, 245)
    mask = cv2.bitwise_or(edges, cv2.bitwise_and(saturation_mask, value_mask))

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    frame_area = width * height
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < frame_area * 0.02 or area > frame_area * 0.92:
            continue
        aspect_ratio = w / h if h else 0
        if aspect_ratio < 0.15 or aspect_ratio > 6:
            continue
        candidates.append((area, (x, y, x + w, y + h)))

    if not candidates:
        return None

    return max(candidates, key=lambda item: item[0])[1]


def estimate_distance_from_bbox(frame, bbox, species, confidence):
    """Estimate distance and a reliability label from an approximate subject box."""
    if not bbox:
        return {
            'value_m': None,
            'display': 'Unknown',
            'accuracy_percent': 0,
            'quality': 'Unavailable',
            'bbox': None,
            'method': 'No subject box available'
        }

    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bbox_width = max(1, x2 - x1)
    bbox_height = max(1, y2 - y1)
    bbox_area_ratio = (bbox_width * bbox_height) / (frame_width * frame_height)
    known_width = SPECIES_WIDTH_METERS.get(species, DEFAULT_OBJECT_WIDTH_METERS)
    focal_length_px = (frame_width / 2) / math.tan(math.radians(CAMERA_HORIZONTAL_FOV_DEGREES / 2))
    distance_m = (known_width * focal_length_px) / bbox_width

    size_score = min(1.0, bbox_area_ratio / 0.20)
    confidence_score = min(1.0, max(0.0, confidence))
    calibration_score = 0.55 if species in SPECIES_WIDTH_METERS else 0.35
    accuracy_percent = int(round((0.45 * confidence_score + 0.35 * size_score + 0.20 * calibration_score) * 100))

    if accuracy_percent >= 75:
        quality = 'High estimate'
    elif accuracy_percent >= 55:
        quality = 'Medium estimate'
    else:
        quality = 'Low estimate'

    return {
        'value_m': round(distance_m, 2),
        'display': f'{distance_m:.2f}',
        'accuracy_percent': accuracy_percent,
        'quality': quality,
        'bbox': [int(x1), int(y1), int(x2), int(y2)],
        'method': 'Approximate width/FOV estimate'
    }


def crop_bbox(frame, bbox, padding_ratio=0.08):
    """Crop a detection box with a little padding for species classification."""
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    padding_x = int((x2 - x1) * padding_ratio)
    padding_y = int((y2 - y1) * padding_ratio)
    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)
    x2 = min(frame_width, x2 + padding_x)
    y2 = min(frame_height, y2 + padding_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def refine_detection_with_classifier(frame, detection, index):
    """Use the project classifier on each YOLO animal crop for custom labels."""
    if not ENABLE_SPECIES_REFINEMENT:
        return detection

    raw_label = detection.get('raw_label')
    if raw_label not in YOLO_LABELS_TO_REFINE:
        return detection

    crop = crop_bbox(frame, detection['bbox'])
    if crop is None or crop.size == 0:
        return detection

    crop_path = f'temp_yolo_crop_{index}.jpg'
    cv2.imwrite(crop_path, crop)
    try:
        crop_result = analyze_image(crop_path)
    except Exception:
        return detection
    finally:
        try:
            os.remove(crop_path)
        except OSError:
            pass

    crop_species = crop_result.get('species')
    crop_confidence = float(crop_result.get('confidence', 0))
    if crop_species not in CUSTOM_SPECIES_LABELS or crop_species == 'Animal':
        return {
            **detection,
            'classifier_species': crop_species,
            'classifier_confidence': crop_confidence,
        }

    if crop_confidence < CUSTOM_SPECIES_CONFIDENCE_THRESHOLD:
        return {
            **detection,
            'classifier_species': crop_species,
            'classifier_confidence': crop_confidence,
        }

    refined = {
        **detection,
        'species': crop_species,
        'classifier_species': crop_species,
        'classifier_confidence': crop_confidence,
        'yolo_species': detection['species'],
        'model': 'YOLOv8 + project species classifier'
    }
    refined['confidence'] = min(1.0, max(detection['confidence'], crop_confidence))
    return refined


def analyze_frame(frame, temp_path='temp_live_frame.jpg'):
    """Save and classify a camera frame using the existing image detector."""
    global LATEST_DETECTION

    if USE_OBJECT_DETECTOR:
        detections = yolo_live_detector.detect_objects(
            frame,
            confidence_threshold=OBJECT_DETECTION_CONFIDENCE_THRESHOLD,
            block=False
        )
        if detections:
            enriched_detections = []
            for index, detection in enumerate(detections, start=1):
                detection = refine_detection_with_classifier(frame, detection, index)
                species = detection['species']
                confidence = float(detection['confidence'])
                distance_info = estimate_distance_from_bbox(frame, detection['bbox'], species, confidence)
                enriched = {
                    **detection,
                    'distance': distance_info['display'],
                    'distance_m': distance_info['value_m'],
                    'distance_accuracy_percent': distance_info['accuracy_percent'],
                    'distance_quality': distance_info['quality'],
                    'distance_method': distance_info['method'],
                }
                enriched_detections.append(enriched)

            top_detection = enriched_detections[0]
            proximity_alert = build_human_animal_alert(frame, enriched_detections)
            result = {
                'species': top_detection['species'],
                'confidence': top_detection['confidence'],
                'conservation_status': 'Detected',
                'bbox': top_detection['bbox'],
                'distance_info': {
                    'value_m': top_detection['distance_m'],
                    'display': top_detection['distance'],
                    'accuracy_percent': top_detection['distance_accuracy_percent'],
                    'quality': top_detection['distance_quality'],
                    'bbox': top_detection['bbox'],
                    'method': top_detection['distance_method'],
                },
                'detections': enriched_detections,
                'proximity_alert': proximity_alert,
                'detector': 'YOLOv8'
            }

            LATEST_DETECTION = {
                'species': top_detection['species'],
                'confidence': top_detection['confidence'],
                'conservation_status': 'Detected',
                'distance': top_detection['distance'],
                'distance_m': top_detection['distance_m'],
                'distance_accuracy_percent': top_detection['distance_accuracy_percent'],
                'distance_quality': top_detection['distance_quality'],
                'distance_method': top_detection['distance_method'],
                'detections': enriched_detections,
                'proximity_alert': proximity_alert,
                'detected': True,
                'timestamp': datetime.utcnow().isoformat() + 'Z'
            }

            return result, top_detection['distance']

        LATEST_DETECTION = {
            'species': None,
            'confidence': 0,
            'conservation_status': None,
            'distance': None,
            'distance_m': None,
            'distance_accuracy_percent': 0,
            'distance_quality': None,
            'distance_method': None,
            'detections': [],
            'proximity_alert': {
                'active': False,
                'message': (
                    'Detector is loading.' if yolo_live_detector.is_loading()
                    else 'No animals or humans detected in the current frame.'
                ),
                'threshold_m': HUMAN_ANIMAL_ALERT_DISTANCE_METERS,
                'nearest_pair': None,
                'human_count': 0,
                'animal_count': 0,
            },
            'detected': False,
            'detector_loading': yolo_live_detector.is_loading(),
            'timestamp': datetime.utcnow().isoformat() + 'Z'
        }
        return None, 'Unknown'

    if not USE_IMAGE_CLASSIFIER_FALLBACK:
        return None, 'Unknown'

    cv2.imwrite(temp_path, frame)

    result = analyze_image(temp_path)

    bbox = result.get('bbox')
    confidence = float(result.get('confidence', 0))
    species = result.get('species', 'Unknown')
    if not bbox:
        bbox = estimate_subject_bbox(frame)
    distance_info = estimate_distance_from_bbox(frame, bbox, species, confidence)
    distance = distance_info['display']

    LATEST_DETECTION = {
        'species': species,
        'confidence': confidence,
        'conservation_status': result.get('conservation_status', 'Unknown'),
        'distance': distance,
        'distance_m': distance_info['value_m'],
        'distance_accuracy_percent': distance_info['accuracy_percent'],
        'distance_quality': distance_info['quality'],
        'distance_method': distance_info['method'],
        'detections': [],
        'proximity_alert': {
            'active': False,
            'message': 'Human-animal proximity needs live multi-object detection.',
            'threshold_m': HUMAN_ANIMAL_ALERT_DISTANCE_METERS,
            'nearest_pair': None,
            'human_count': 0,
            'animal_count': 0,
        },
        'detected': confidence >= CONFIDENCE_THRESHOLD,
        'timestamp': datetime.utcnow().isoformat() + 'Z'
    }
    result['bbox'] = bbox
    result['distance_info'] = distance_info

    return result, distance


def create_camera_capture(camera_index=CAMERA_INDEX):
    """Open the webcam with low-latency settings."""
    if os.name == 'nt':
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


def get_latest_detection():
    """Return the most recent live camera classification."""
    return LATEST_DETECTION


def draw_detection_overlay(frame, result, distance, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Draw the latest classification result on a frame."""
    if not result:
        cv2.putText(
            frame,
            "Waiting for detection...",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 165, 255),
            2
        )
        return frame

    detections = result.get('detections') or []
    if detections:
        proximity_alert = result.get('proximity_alert') or {}
        if proximity_alert.get('active'):
            cv2.rectangle(frame, (8, 8), (frame.shape[1] - 8, 92), (0, 0, 180), -1)
            cv2.putText(
                frame,
                "HUMAN-ANIMAL PROXIMITY ALERT",
                (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2
            )
            cv2.putText(
                frame,
                proximity_alert.get('message', 'Animal is close to a human.'),
                (20, 76),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )
            nearest_pair = proximity_alert.get('nearest_pair') or {}
            animal_bbox = nearest_pair.get('animal_bbox')
            human_bbox = nearest_pair.get('human_bbox')
            if animal_bbox and human_bbox:
                animal_center = tuple(int(value) for value in bbox_center(animal_bbox))
                human_center = tuple(int(value) for value in bbox_center(human_bbox))
                cv2.line(frame, animal_center, human_center, (0, 0, 255), 3)

        cv2.putText(
            frame,
            f"OBJECT DETECTION: {len(detections)} found",
            (20, 126 if proximity_alert.get('active') else 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
        for index, detection in enumerate(detections, start=1):
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection.get('confidence', 0)
            label = (
                f"{index}. {detection['species']} {confidence * 100:.1f}% "
                f"{detection.get('distance', 'Unknown')}m "
                f"{detection.get('distance_accuracy_percent', 0)}%"
            )
            if detection.get('yolo_species'):
                label = f"{label} refined from {detection['yolo_species']}"
            color = (0, 255, 0) if confidence >= OBJECT_DETECTION_CONFIDENCE_THRESHOLD else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(24, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
        return frame

    species = result.get('species', 'Unknown')
    confidence = result.get('confidence', 0)
    bbox = result.get('bbox')
    distance_info = result.get('distance_info', {})
    color = (0, 255, 0) if confidence >= confidence_threshold else (0, 165, 255)
    status = "DETECTED" if confidence >= confidence_threshold else "LOW CONFIDENCE"

    cv2.putText(frame, status, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(
        frame,
        f"{species}: {confidence * 100:.1f}%",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )
    cv2.putText(
        frame,
        f"Distance: {distance}m ({distance_info.get('quality', 'Approx')})",
        (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    if bbox:
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        cv2.putText(
            frame,
            f"{species} ({distance}m, {distance_info.get('accuracy_percent', 0)}%)",
            (bbox[0], bbox[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    return frame


def generate_camera_frames(
    camera_index=CAMERA_INDEX,
    frame_skip=FRAME_SKIP,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    temp_path='temp_web_live_frame.jpg'
):
    """Yield annotated JPEG frames for Flask's multipart video response."""
    if not USE_OBJECT_DETECTOR and USE_IMAGE_CLASSIFIER_FALLBACK and not initialize_detector():
        raise RuntimeError("Could not initialize image detector. Please ensure models are trained.")

    if USE_OBJECT_DETECTOR:
        yolo_live_detector.start_background_load()

    cap = create_camera_capture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible.")

    frame_count = 0
    latest_result = None
    latest_distance = 'Unknown'

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count > 3 and frame_count % frame_skip == 0:
                latest_result, latest_distance = analyze_frame(frame, temp_path=temp_path)

            draw_detection_overlay(frame, latest_result, latest_distance, confidence_threshold)
            ok, buffer = cv2.imencode('.jpg', frame)
            if not ok:
                continue

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n'
            )
    finally:
        cap.release()


def main():
    if not USE_OBJECT_DETECTOR and USE_IMAGE_CLASSIFIER_FALLBACK and not initialize_detector():
        print("Error: Could not initialize image detector. Please ensure models are trained.")
        exit(1)

    if USE_OBJECT_DETECTOR:
        yolo_live_detector.start_background_load()

    cap = create_camera_capture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Camera not accessible.", flush=True)
        return

    print("Starting live animal detection. Press 'q' to quit.", flush=True)
    print(
        f"Camera index: {CAMERA_INDEX} | Frame skip: {FRAME_SKIP} | "
        f"Detection threshold: {CONFIDENCE_THRESHOLD:.2f}",
        flush=True
    )
    frame_count = 0
    processed_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.", flush=True)
            break
        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            cv2.imshow('Live Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Save frame to temp file or pass directly if supported
        result, distance = analyze_frame(frame)
        processed_count += 1
        if not result:
            draw_detection_overlay(frame, result, distance)
            cv2.imshow('Live Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        species = result.get('species')
        confidence = result.get('confidence', 0)

        status = "DETECTED" if confidence >= CONFIDENCE_THRESHOLD else "below threshold"
        if PRINT_EVERY_FRAME or confidence >= CONFIDENCE_THRESHOLD:
            print(
                f"Frame {processed_count}: {status} | {species} | "
                f"Confidence: {confidence*100:.1f}% | Distance: {distance}m",
                flush=True
            )

        draw_detection_overlay(frame, result, distance)
        cv2.imshow('Live Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
