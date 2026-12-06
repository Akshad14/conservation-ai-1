import cv2
import math
import numpy as np
import os
import tempfile
from collections import deque
from datetime import datetime
from new_image_detector import analyze_image, initialize_detector
import yolo_live_detector
import utils

# Camera index (0 is usually the laptop/default camera; 1+ are often external webcams)
CAMERA_INDEX = 0
MAX_CAMERA_INDEX = 5
DEFAULT_CAMERA_OPTION_COUNT = 2
FRAME_SKIP = 6  # Process fewer frames so camera preview stays responsive
CONFIDENCE_THRESHOLD = 0.7  # Adjust as needed
OBJECT_DETECTION_CONFIDENCE_THRESHOLD = 0.55
CUSTOM_SPECIES_CONFIDENCE_THRESHOLD = 0.82
HUMAN_ANIMAL_ALERT_DISTANCE_METERS = 20.0
USE_OBJECT_DETECTOR = True
USE_IMAGE_CLASSIFIER_FALLBACK = False
ENABLE_SPECIES_REFINEMENT = True
PRINT_EVERY_FRAME = True  # Helpful while testing live camera behavior
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 24
FIRST_DETECTION_FRAME = 2
TIGER_CLASSIFIER_MIN_CONFIDENCE = 0.72
TIGER_VISUAL_MIN_PROBABILITY = 0.55
TIGER_VISUAL_MIN_SCORE = 0.55
TEMPORAL_HISTORY_SIZE = 5
TEMPORAL_MIN_SCORE = 1.20

# Approximate animal size in pixels for 20m (needs calibration)
MIN_ANIMAL_SIZE = 50  # Placeholder, adjust after testing
LATEST_DETECTION = None
RECENT_TOP_DETECTIONS = deque(maxlen=TEMPORAL_HISTORY_SIZE)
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
    'tiger'
}
REFINEMENT_COMPATIBLE_SPECIES = {
    'cat': {'Cat', 'DomesticCat', 'Tiger', 'AmurLeopard'},
    'dog': {'Dog', 'GrayWolf'},
    'bear': {'Bear'},
    'cow': {'Cow', 'JavanRhino', 'NorthernWhiteRhino'},
    'horse': {'Horse', 'JavanRhino', 'NorthernWhiteRhino'},
    'elephant': {'Elephant'},
    'zebra': {'Zebra'},
    'giraffe': {'Giraffe'},
    'sheep': {'Sheep'},
    'bird': {'Bird'},
    'tiger': {'Tiger'},
}


def is_species_refinement_compatible(raw_label, crop_species):
    """Only allow crop classification to refine plausible YOLO broad classes."""
    if not crop_species:
        return False
    compatible_species = REFINEMENT_COMPATIBLE_SPECIES.get(raw_label, set())
    return crop_species in compatible_species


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


def enrich_detection_with_species_details(detection):
    """Attach catalog metadata so live results can show conservation context."""
    species_info = utils.get_species_info(detection.get('species'))
    conservation_status = species_info.get('conservation_status', 'Unknown')
    return {
        **detection,
        'species': species_info.get('name', detection.get('species')),
        'scientific_name': species_info.get('scientific_name', 'Unknown'),
        'conservation_status': conservation_status,
        'endangered': utils.is_endangered_status(conservation_status),
        'species_details_url': f"/species/{species_info.get('name', detection.get('species'))}",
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


def score_tiger_visual_features(crop):
    """Return a simple tiger-likeness score based on orange fur and dark stripes."""
    if crop is None or crop.size == 0:
        return 0.0

    resized = cv2.resize(crop, (224, 224))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    orange_mask = cv2.inRange(hsv, (5, 45, 45), (32, 255, 255))
    dark_mask = cv2.inRange(hsv, (0, 0, 0), (180, 180, 95))
    orange_ratio = float(np.mean(orange_mask > 0))
    dark_ratio = float(np.mean(dark_mask > 0))

    edges = cv2.Canny(gray, 60, 150)
    stripe_mask = cv2.bitwise_and(edges, dark_mask)
    stripe_ratio = float(np.mean(stripe_mask > 0))

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    elongated_stripes = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area < 18:
            continue
        aspect_ratio = max(w, h) / max(1, min(w, h))
        if aspect_ratio >= 2.2:
            elongated_stripes += 1

    stripe_count_score = min(1.0, elongated_stripes / 10)
    orange_score = min(1.0, orange_ratio / 0.22)
    dark_score = min(1.0, dark_ratio / 0.16)
    edge_score = min(1.0, stripe_ratio / 0.035)

    return (
        0.40 * orange_score
        + 0.25 * dark_score
        + 0.20 * edge_score
        + 0.15 * stripe_count_score
    )


def classify_detection_crop(crop, index):
    """Run the project species classifier on an in-memory crop."""
    suffix = f'_{index}.jpg'
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix='conservation_live_crop_',
            suffix=suffix,
            delete=False
        ) as temp_file:
            temp_name = temp_file.name

        cv2.imwrite(temp_name, crop)
        return analyze_image(temp_name)
    finally:
        if temp_name:
            try:
                os.remove(temp_name)
            except OSError:
                pass


def build_refined_detection(detection, species, confidence, model_name, extra=None):
    yolo_confidence = float(detection.get('confidence', 0))
    refined = {
        **detection,
        'species': species,
        'yolo_species': detection['species'],
        'model': model_name,
        'confidence': min(1.0, max(0.0, confidence)),
        'yolo_confidence': yolo_confidence,
    }
    if extra:
        refined.update(extra)
    return refined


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

    try:
        crop_result = classify_detection_crop(crop, index)
    except Exception:
        crop_result = {}

    crop_species = crop_result.get('species')
    crop_confidence = float(crop_result.get('confidence', 0))
    probabilities = crop_result.get('probability_distribution') or {}
    tiger_probability = float(probabilities.get('Tiger', 0))
    tiger_visual_score = score_tiger_visual_features(crop)

    if raw_label == 'cat':
        tiger_confidence = max(crop_confidence if crop_species == 'Tiger' else 0, tiger_probability)
        if (
            tiger_confidence >= TIGER_CLASSIFIER_MIN_CONFIDENCE
            and tiger_probability >= TIGER_VISUAL_MIN_PROBABILITY
            and tiger_visual_score >= TIGER_VISUAL_MIN_SCORE
        ):
            combined_confidence = min(
                1.0,
                (0.65 * tiger_confidence)
                + (0.20 * tiger_visual_score)
                + (0.15 * float(detection.get('confidence', 0)))
            )
            return build_refined_detection(
                detection,
                'Tiger',
                combined_confidence,
                'YOLOv8 + tiger species refinement',
                {
                    'classifier_species': crop_species,
                    'classifier_confidence': crop_confidence,
                    'tiger_probability': tiger_probability,
                    'tiger_visual_score': tiger_visual_score,
                }
            )

    if crop_species not in CUSTOM_SPECIES_LABELS or crop_species == 'Animal':
        return {
            **detection,
            'classifier_species': crop_species,
            'classifier_confidence': crop_confidence,
            'tiger_probability': tiger_probability,
            'tiger_visual_score': tiger_visual_score,
        }

    if not is_species_refinement_compatible(raw_label, crop_species):
        return {
            **detection,
            'classifier_species': crop_species,
            'classifier_confidence': crop_confidence,
            'tiger_probability': tiger_probability,
            'tiger_visual_score': tiger_visual_score,
            'refinement_rejected': 'Classifier species is not compatible with YOLO object class',
        }

    if crop_confidence < CUSTOM_SPECIES_CONFIDENCE_THRESHOLD:
        return {
            **detection,
            'classifier_species': crop_species,
            'classifier_confidence': crop_confidence,
            'tiger_probability': tiger_probability,
            'tiger_visual_score': tiger_visual_score,
        }

    combined_confidence = min(
        1.0,
        (0.70 * crop_confidence) + (0.30 * float(detection.get('confidence', 0)))
    )
    return build_refined_detection(
        detection,
        crop_species,
        combined_confidence,
        'YOLOv8 + project species classifier',
        {
            'classifier_species': crop_species,
            'classifier_confidence': crop_confidence,
            'tiger_probability': tiger_probability,
            'tiger_visual_score': tiger_visual_score,
        }
    )


def stabilize_live_detections(detections):
    """Use a short history to avoid changing the displayed species on one noisy frame."""
    global RECENT_TOP_DETECTIONS

    if not detections:
        RECENT_TOP_DETECTIONS.clear()
        return detections, None

    detections = sorted(
        detections,
        key=lambda item: float(item.get('confidence', 0)),
        reverse=True
    )
    current_top = detections[0]
    RECENT_TOP_DETECTIONS.append({
        'species': current_top.get('species'),
        'confidence': float(current_top.get('confidence', 0)),
    })

    species_scores = {}
    for item in RECENT_TOP_DETECTIONS:
        species = item.get('species')
        if not species:
            continue
        species_scores[species] = species_scores.get(species, 0.0) + item.get('confidence', 0.0)

    if not species_scores:
        return detections, current_top

    stable_species, stable_score = max(species_scores.items(), key=lambda item: item[1])
    if stable_species != current_top.get('species') and stable_score >= TEMPORAL_MIN_SCORE:
        for detection in detections:
            if detection.get('species') == stable_species:
                detection['stability_score'] = round(stable_score, 3)
                detection['stabilized'] = True
                detections.remove(detection)
                detections.insert(0, detection)
                return detections, detection

    current_top['stability_score'] = round(species_scores.get(current_top.get('species'), 0.0), 3)
    current_top['stabilized'] = current_top['stability_score'] >= TEMPORAL_MIN_SCORE
    return detections, current_top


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
                enriched_detections.append(enrich_detection_with_species_details(enriched))

            enriched_detections, top_detection = stabilize_live_detections(enriched_detections)
            proximity_alert = build_human_animal_alert(frame, enriched_detections)
            result = {
                'species': top_detection['species'],
                'confidence': top_detection['confidence'],
                'scientific_name': top_detection.get('scientific_name'),
                'conservation_status': top_detection.get('conservation_status', 'Unknown'),
                'endangered': top_detection.get('endangered', False),
                'species_details_url': top_detection.get('species_details_url'),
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
                'scientific_name': top_detection.get('scientific_name'),
                'conservation_status': top_detection.get('conservation_status', 'Unknown'),
                'endangered': top_detection.get('endangered', False),
                'species_details_url': top_detection.get('species_details_url'),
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

        RECENT_TOP_DETECTIONS.clear()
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
    species_info = utils.get_species_info(species)
    species = species_info.get('name', species)
    if not bbox:
        bbox = estimate_subject_bbox(frame)
    distance_info = estimate_distance_from_bbox(frame, bbox, species, confidence)
    distance = distance_info['display']

    LATEST_DETECTION = {
        'species': species,
        'confidence': confidence,
        'scientific_name': species_info.get('scientific_name', 'Unknown'),
        'conservation_status': species_info.get('conservation_status', result.get('conservation_status', 'Unknown')),
        'endangered': utils.is_endangered_status(species_info.get('conservation_status')),
        'species_details_url': f"/species/{species}",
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


def normalize_camera_index(camera_index=CAMERA_INDEX):
    """Return a safe integer OpenCV camera index."""
    try:
        parsed_index = int(camera_index)
    except (TypeError, ValueError):
        return CAMERA_INDEX

    if parsed_index < 0 or parsed_index > MAX_CAMERA_INDEX:
        return CAMERA_INDEX
    return parsed_index


def get_camera_label(camera_index):
    """Provide friendly labels for common local camera indexes."""
    if camera_index == 0:
        return "Laptop Camera"
    if camera_index == 1:
        return "Web Camera"
    return f"Camera {camera_index}"


def get_available_cameras(max_camera_index=MAX_CAMERA_INDEX, probe=False):
    """Return camera choices quickly, with optional slower hardware probing."""
    if not probe:
        return [
            {
                "index": camera_index,
                "label": get_camera_label(camera_index),
                "default": camera_index == CAMERA_INDEX,
            }
            for camera_index in range(DEFAULT_CAMERA_OPTION_COUNT)
        ]

    available_cameras = []

    for camera_index in range(max_camera_index + 1):
        cap = create_camera_capture(camera_index)
        try:
            if not cap.isOpened():
                continue

            ret, _ = cap.read()
            if ret:
                available_cameras.append({
                    "index": camera_index,
                    "label": get_camera_label(camera_index),
                    "default": camera_index == CAMERA_INDEX,
                })
        finally:
            cap.release()

    if not available_cameras:
        available_cameras.append({
            "index": CAMERA_INDEX,
            "label": get_camera_label(CAMERA_INDEX),
            "default": True,
        })

    return available_cameras


def get_latest_detection():
    """Return the most recent live camera classification."""
    return LATEST_DETECTION


def draw_detection_overlay(frame, result, distance, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Draw the latest classification result on a frame."""
    if not result:
        message = (
            "Loading detection model..."
            if USE_OBJECT_DETECTOR and yolo_live_detector.is_loading()
            else "Scanning for animals or humans..."
        )
        cv2.putText(
            frame,
            message,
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
            status = detection.get('conservation_status')
            status_suffix = f" [{status}]" if detection.get('endangered') and status else ""
            label = (
                f"{index}. {detection['species']} {confidence * 100:.1f}% "
                f"{detection.get('distance', 'Unknown')}m "
                f"{detection.get('distance_accuracy_percent', 0)}%"
                f"{status_suffix}"
            )
            if detection.get('yolo_species'):
                label = f"{label} refined from {detection['yolo_species']}"
            if detection.get('endangered'):
                color = (0, 0, 255)
            else:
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
    conservation_status = result.get('conservation_status', 'Unknown')
    bbox = result.get('bbox')
    distance_info = result.get('distance_info', {})
    color = (0, 0, 255) if result.get('endangered') else (0, 255, 0) if confidence >= confidence_threshold else (0, 165, 255)
    status = "ENDANGERED DETECTED" if result.get('endangered') else "DETECTED" if confidence >= confidence_threshold else "LOW CONFIDENCE"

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
        f"Status: {conservation_status}",
        (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )
    cv2.putText(
        frame,
        f"Distance: {distance}m ({distance_info.get('quality', 'Approx')})",
        (20, 144),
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
    camera_index = normalize_camera_index(camera_index)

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
            should_analyze = (
                frame_count == FIRST_DETECTION_FRAME
                or frame_count % frame_skip == 0
            )
            if should_analyze:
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
    latest_result = None
    latest_distance = 'Unknown'
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.", flush=True)
            break
        frame_count += 1
        should_analyze = (
            frame_count == FIRST_DETECTION_FRAME
            or frame_count % FRAME_SKIP == 0
        )
        if should_analyze:
            latest_result, latest_distance = analyze_frame(frame)
            processed_count += 1

        if not latest_result:
            draw_detection_overlay(frame, latest_result, latest_distance)
            cv2.imshow('Live Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        species = latest_result.get('species')
        confidence = latest_result.get('confidence', 0)

        status = "DETECTED" if confidence >= CONFIDENCE_THRESHOLD else "below threshold"
        if should_analyze and (PRINT_EVERY_FRAME or confidence >= CONFIDENCE_THRESHOLD):
            print(
                f"Frame {processed_count}: {status} | {species} | "
                f"Confidence: {confidence*100:.1f}% | Distance: {latest_distance}m",
                flush=True
            )

        draw_detection_overlay(frame, latest_result, latest_distance)
        cv2.imshow('Live Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
