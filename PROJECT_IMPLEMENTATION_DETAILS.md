# Conservation AI Project Implementation Details

## Overview

This project is a Flask-based wildlife conservation platform for detecting animal species from uploaded images, uploaded audio files, and a live camera feed. It also stores detection history, displays species information, and records live animal detection locations on a Google Maps page.

## Tech Stack

### Backend

- Python
- Flask
- Flask-SQLAlchemy
- SQLite
- OpenCV
- Pillow
- NumPy
- scikit-learn
- librosa

### Frontend

- HTML / Jinja templates
- Bootstrap 5
- JavaScript
- Chart.js
- Font Awesome

### Machine Learning

- Image model: scikit-learn classifier trained from handcrafted image features
- Audio model: scikit-learn classifier trained from audio features
- Model files stored as `.pkl`

## Project Structure

```text
conservation-ai/
├── app.py
├── main.py
├── models.py
├── new_image_detector.py
├── new_audio_detector.py
├── live_camera_detection.py
├── utils.py
├── models/
│   ├── image_classifier_model.pkl
│   ├── image_label_encoder.pkl
│   ├── audio_classifier_model.pkl
│   └── audio_label_encoder.pkl
├── scripts/
│   ├── train_image_model.py
│   ├── train_audio_model.py
│   └── populate_species_db.py
├── datasets/
│   ├── images/training/
│   └── audio/training/
├── templates/
│   ├── index.html
│   ├── image_analysis.html
│   ├── audio_analysis.html
│   ├── live_camera.html
│   ├── animal_locations.html
│   ├── detection_history.html
│   ├── species_list.html
│   └── species_info.html
├── static/
│   ├── css/custom.css
│   ├── js/
│   └── data/
└── uploads/
```

## Application Entry Point

`main.py` starts the Flask app on port `8000`.

```powershell
.\.venv\Scripts\python.exe main.py
```

Open:

```text
http://127.0.0.1:8000
```

## Main Flask Routes

Defined in `app.py`:

```text
GET  /
POST /upload_image
POST /upload_audio
GET  /detection_history
GET  /species
GET  /species/<species_name>
GET  /live_camera
GET  /live_camera_feed
GET  /live_camera_status
GET  /animal_locations
POST /animal_locations
```

## Database Models

Defined in `models.py`.

### Upload

Stores uploaded image/audio detections.

### Species

Stores species metadata.

### AnimalSighting

Stores live camera detections with browser location:

```python
class AnimalSighting(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    species_detected = db.Column(db.String(255), nullable=False)
    confidence_score = db.Column(db.Float, nullable=False)
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    google_maps_url = db.Column(db.String(500), nullable=False)
    source = db.Column(db.String(50), default='live_camera')
    detected_at = db.Column(db.DateTime, default=datetime.utcnow)
```

## Image Detection

Implemented in `new_image_detector.py`.

Model files:

```text
models/image_classifier_model.pkl
models/image_label_encoder.pkl
```

Main function:

```python
analyze_image(image_path)
```

Example response:

```python
{
    "species": "Tiger",
    "confidence": 0.91,
    "endangered": True,
    "conservation_status": "Endangered",
    "probability_distribution": {
        "Tiger": 0.91,
        "Dog": 0.03
    }
}
```

The image model uses handcrafted features:

- RGB channel mean
- RGB channel standard deviation
- RGB histograms
- spotted pattern intensity
- orange/tan intensity
- gray intensity
- blue background intensity
- edge density

## Image Model Training

Each class has its own folder:

```text
datasets/images/training/Tiger/
datasets/images/training/Dog/
datasets/images/training/Cat/
datasets/images/training/Human/
datasets/images/training/Vaquita/
```

Folder names become model labels.

Train:

```powershell
.\.venv\Scripts\python.exe scripts\train_image_model.py
```

This regenerates:

```text
models/image_classifier_model.pkl
models/image_label_encoder.pkl
```

## Audio Detection

Implemented in `new_audio_detector.py`.

Model files:

```text
models/audio_classifier_model.pkl
models/audio_label_encoder.pkl
```

Main function:

```python
analyze_audio(audio_path)
```

Audio features include MFCCs, spectral centroid, zero-crossing rate, spectral rolloff, tempo, and chroma features.

Train audio model:

```powershell
.\.venv\Scripts\python.exe scripts\train_audio_model.py
```

## Upload Image Flow

```text
User uploads image
        ↓
POST /upload_image
        ↓
File saved to uploads/
        ↓
new_image_detector.analyze_image(filepath)
        ↓
utils.get_species_info(species)
        ↓
Detection saved in Upload table
        ↓
Render image_analysis.html
```

## Upload Audio Flow

```text
User uploads audio
        ↓
POST /upload_audio
        ↓
File saved to uploads/
        ↓
new_audio_detector.analyze_audio(filepath)
        ↓
utils.get_species_info(species)
        ↓
Detection saved in Upload table
        ↓
Render audio_analysis.html
```

## Live Camera Detection

Implemented in `live_camera_detection.py`.

Standalone run:

```powershell
.\.venv\Scripts\python.exe live_camera_detection.py
```

Important constants:

```python
CAMERA_INDEX = 0
FRAME_SKIP = 5
CONFIDENCE_THRESHOLD = 0.7
```

Core functions:

```python
analyze_frame(frame)
draw_detection_overlay(frame, result, distance)
generate_camera_frames()
get_latest_detection()
```

## Live Camera Web Integration

### `/live_camera`

Renders:

```text
templates/live_camera.html
```

Shows live stream, current settings, and location capture controls.

### `/live_camera_feed`

Streams MJPEG frames to the browser:

```python
Response(
    live_camera_detection.generate_camera_frames(),
    mimetype='multipart/x-mixed-replace; boundary=frame'
)
```

### `/live_camera_status`

Returns latest detection JSON:

```json
{
  "species": "Vaquita",
  "confidence": 0.95,
  "conservation_status": "Critically Endangered",
  "distance": "Unknown",
  "detected": true,
  "timestamp": "2026-05-01T12:00:00Z"
}
```

## Animal Location Mapping

Browser location flow:

1. User opens `/live_camera`
2. User clicks **Enable Location**
3. Browser asks for GPS/location permission
4. JavaScript polls `/live_camera_status`
5. If a confident animal detection is available, it sends location to Flask
6. Flask saves it in `AnimalSighting`
7. Location appears on `/animal_locations`

Save endpoint:

```text
POST /animal_locations
```

Payload:

```json
{
  "species": "Vaquita",
  "confidence": 0.95,
  "latitude": 19.076,
  "longitude": 72.8777,
  "detected_at": "2026-05-01T12:00:00Z",
  "source": "live_camera"
}
```

Google Maps URL:

```python
google_maps_url = f"https://www.google.com/maps?q={latitude},{longitude}"
```

### `/animal_locations`

Renders:

```text
templates/animal_locations.html
```

Shows species name, confidence, detection time, latitude, longitude, embedded Google Map, and a link to open Google Maps.

## Species Database

The species page combines:

```text
static/data/endangered_species.json
static/data/rare_endangered_species.json
datasets/images/training/*
```

Implemented in `utils.py`.

Important functions:

```python
load_all_species_data()
get_training_species_names()
get_species_catalog()
get_species_info(species_name)
```

## Detection History

`/detection_history` shows recent upload detections:

```python
recent_uploads = Upload.query.order_by(
    Upload.uploaded_at.desc()
).limit(20).all()
```

## Retraining Workflow

Create a folder:

```text
datasets/images/training/Lion/
```

Add images:

```text
datasets/images/training/Lion/lion_01.jpg
datasets/images/training/Lion/lion_02.jpg
datasets/images/training/Lion/lion_03.jpg
```

Retrain:

```powershell
.\.venv\Scripts\python.exe scripts\train_image_model.py
```

Restart Flask:

```powershell
.\.venv\Scripts\python.exe main.py
```

Verify prediction:

```powershell
.\.venv\Scripts\python.exe -c "from new_image_detector import analyze_image; print(analyze_image('temp_web_live_frame.jpg'))"
```

## Current Limitations

### Image Model

- Classifies the whole frame
- Does not return bounding boxes
- Does not isolate animals from the background
- May fail when the animal is small in the frame
- Accuracy depends heavily on training image variety

### Distance Estimation

Distance currently shows:

```text
Unknown
```

Reason: the model does not return bounding boxes.

Distance estimation needs an object detection model such as YOLO, Faster R-CNN, SSD, or MobileNet object detector.

### Live Camera

- Only one camera index is configured
- Multiple browser tabs can compete for camera access
- Browser location depends on user permission
- Location works best on HTTPS or localhost

## Recommended Improvements

### Add More Training Images

Recommended per class:

```text
50-100 images
```

Include different lighting, angles, backgrounds, close-ups, far shots, live camera screenshots, and phone-screen examples.

### Add Object Detection

Recommended model:

```text
YOLOv8 / YOLOv11
```

Benefits:

- Animal bounding boxes
- Better live detection
- Distance estimation support
- Multiple animals in one frame

### Improve Species Metadata

Add missing animals to:

```text
static/data/endangered_species.json
```

### Add Location Filtering

To avoid repeated saved detections:

- Add cooldown per species
- Add minimum distance change
- Add duplicate detection prevention
- Use confidence threshold per class

## Useful Commands

Start app:

```powershell
.\.venv\Scripts\python.exe main.py
```

Train image model:

```powershell
.\.venv\Scripts\python.exe scripts\train_image_model.py
```

Train audio model:

```powershell
.\.venv\Scripts\python.exe scripts\train_audio_model.py
```

Run standalone live camera:

```powershell
.\.venv\Scripts\python.exe live_camera_detection.py
```

Test image prediction:

```powershell
.\.venv\Scripts\python.exe -c "from new_image_detector import analyze_image; print(analyze_image('temp_web_live_frame.jpg'))"
```
