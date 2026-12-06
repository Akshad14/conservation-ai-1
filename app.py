from dotenv import load_dotenv
import os
import logging
from datetime import datetime
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for, send_from_directory, Response
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename
import live_camera_detection
import new_audio_detector as audio_detector
import new_image_detector as image_detector
import utils

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

class Base(DeclarativeBase):
    pass

db = SQLAlchemy(model_class=Base)
# create the app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "default-secret-key-for-development")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)  # needed for url_for to generate with https

# Configure the database, relative to the app instance folder
database_url = os.environ.get(
    "DATABASE_URL",
    "sqlite:///conservation.db"
)
logger.info(f"Using database URL: {database_url}")
app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 300,
    "pool_pre_ping": True,
}

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size
ALLOWED_AUDIO_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a'}
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png'}

# Initialize the app with the extension
db.init_app(app)

with app.app_context():
    # Make sure to import the models here or their tables won't be created
    import models  # noqa: F401
    db.create_all()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detection_history')
def detection_history():
    from models import Upload
    # Get the most recent 20 detections
    recent_uploads = Upload.query.order_by(Upload.uploaded_at.desc()).limit(20).all()
    return render_template('detection_history.html', uploads=recent_uploads)

@app.route('/live_camera')
def live_camera():
    camera_options = live_camera_detection.get_available_cameras()
    return render_template(
        'live_camera.html',
        confidence_threshold=live_camera_detection.CONFIDENCE_THRESHOLD,
        frame_skip=live_camera_detection.FRAME_SKIP,
        alert_distance_m=live_camera_detection.HUMAN_ANIMAL_ALERT_DISTANCE_METERS,
        live_detectable_species=utils.get_live_detectable_endangered_species(),
        camera_options=camera_options,
        selected_camera_index=camera_options[0]['index']
    )

@app.route('/live_camera_feed')
def live_camera_feed():
    camera_index = live_camera_detection.normalize_camera_index(request.args.get('camera', live_camera_detection.CAMERA_INDEX))
    try:
        return Response(
            live_camera_detection.generate_camera_frames(camera_index=camera_index),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    except RuntimeError as e:
        logger.error(f"Error starting live camera feed: {str(e)}")
        return str(e), 503

@app.route('/live_camera_sources')
def live_camera_sources():
    probe = request.args.get('probe') == '1'
    return jsonify({
        'cameras': live_camera_detection.get_available_cameras(probe=probe),
        'probe': probe
    })

@app.route('/live_camera_status')
def live_camera_status():
    detection = live_camera_detection.get_latest_detection()
    return jsonify(detection or {
        'detected': False,
        'species': None,
        'confidence': 0,
        'scientific_name': None,
        'conservation_status': None,
        'endangered': False,
        'species_details_url': None,
        'distance': None,
        'distance_m': None,
        'distance_accuracy_percent': 0,
        'distance_quality': None,
        'distance_method': None,
        'detections': [],
        'proximity_alert': {
            'active': False,
            'message': 'No live proximity alert yet.',
            'threshold_m': live_camera_detection.HUMAN_ANIMAL_ALERT_DISTANCE_METERS,
            'nearest_pair': None,
            'human_count': 0,
            'animal_count': 0,
        },
        'detector_loading': False,
        'timestamp': None
    })

@app.route('/animal_locations')
def animal_locations():
    from models import AnimalSighting
    sightings = AnimalSighting.query.order_by(AnimalSighting.detected_at.desc()).limit(50).all()
    return render_template(
        'animal_locations.html',
        sightings=sightings,
        alert_distance_m=live_camera_detection.HUMAN_ANIMAL_ALERT_DISTANCE_METERS
    )

@app.route('/animal_locations', methods=['POST'])
def save_animal_location():
    data = request.get_json(silent=True) or {}
    species = data.get('species')
    confidence = data.get('confidence')
    latitude = data.get('latitude')
    longitude = data.get('longitude')
    detected_at = data.get('detected_at')

    if not species or confidence is None or latitude is None or longitude is None:
        return jsonify({'error': 'species, confidence, latitude, and longitude are required'}), 400

    try:
        latitude = float(latitude)
        longitude = float(longitude)
        confidence = float(confidence)
    except (TypeError, ValueError):
        return jsonify({'error': 'confidence, latitude, and longitude must be numbers'}), 400

    parsed_detected_at = None
    if detected_at:
        try:
            parsed_detected_at = datetime.fromisoformat(detected_at.replace('Z', '+00:00')).replace(tzinfo=None)
        except ValueError:
            parsed_detected_at = None

    google_maps_url = f"https://www.google.com/maps?q={latitude},{longitude}"

    from models import AnimalSighting
    sighting = AnimalSighting(
        species_detected=species,
        confidence_score=confidence,
        latitude=latitude,
        longitude=longitude,
        google_maps_url=google_maps_url,
        source=data.get('source', 'live_camera'),
        detected_at=parsed_detected_at or datetime.utcnow()
    )
    db.session.add(sighting)
    db.session.commit()

    return jsonify({
        'id': sighting.id,
        'google_maps_url': sighting.google_maps_url
    }), 201

def allowed_audio_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_AUDIO_EXTENSIONS

def allowed_image_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

@app.route('/upload_audio', methods=['POST'])
def upload_audio():
    if 'audio_file' not in request.files:
        flash('No file part', 'error')
        return redirect(request.url)
    
    file = request.files['audio_file']
    
    if file.filename == '':
        flash('No selected file', 'error')
        return redirect(request.url)
    
    if file and allowed_audio_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Process the audio file
            species_info = audio_detector.analyze_audio(filepath)
            
            # Get more information about the detected species
            species_details = utils.get_species_info(species_info['species'])
            
            # Save the detection result to the database - convert to JSON for safety
            import json
            
            # Convert NumPy values to Python native types for JSON serialization
            detection_result = {
                'species': species_info['species'],
                'model_label': species_info.get('model_label', species_info['species']),
                'confidence': float(species_info['confidence']),
                'endangered': bool(species_info['endangered']),
                'conservation_status': species_info['conservation_status'],
                'probability_distribution': {
                    k: float(v) for k, v in species_info['probability_distribution'].items()
                }
            }
            
            from models import Upload
            upload = Upload(
                filename=filename,
                file_type='audio',
                detection_result=json.dumps(detection_result),
                species_detected=species_info['species'],
                confidence_score=float(species_info['confidence'])
            )
            db.session.add(upload)
            db.session.commit()
            logger.info(f"Saved audio analysis to database: {filename}")
            
            return render_template(
                'audio_analysis.html',
                analysis_result=species_info,
                species_details=species_details,
                filename=filename
            )
        except Exception as e:
            logger.error(f"Error analyzing audio: {str(e)}")
            flash(f"Error analyzing audio: {str(e)}", 'error')
            return redirect(url_for('index'))
    
    flash('Invalid file type. Please upload a WAV, MP3, or OGG file.', 'error')
    return redirect(url_for('index'))

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'image_file' not in request.files:
        flash('No file part', 'error')
        return redirect(request.url)
    
    file = request.files['image_file']
    
    if file.filename == '':
        flash('No selected file', 'error')
        return redirect(request.url)
    
    if file and allowed_image_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Process the image file
            species_info = image_detector.analyze_image(filepath)
            
            # Get more information about the detected species
            species_details = utils.get_species_info(species_info['species'])
            
            # Save the detection result to the database - convert to JSON for safety
            import json
            
            # Convert values to Python native types for JSON serialization
            detection_result = {
                'species': species_info['species'],
                'confidence': float(species_info['confidence']),
                'endangered': bool(species_info['endangered']),
                'conservation_status': species_info['conservation_status'],
                'probability_distribution': {
                    k: float(v) for k, v in species_info['probability_distribution'].items()
                } if 'probability_distribution' in species_info else {}
            }
            
            from models import Upload
            upload = Upload(
                filename=filename,
                file_type='image',
                detection_result=json.dumps(detection_result),
                species_detected=species_info['species'],
                confidence_score=float(species_info['confidence'])
            )
            db.session.add(upload)
            db.session.commit()
            logger.info(f"Saved image analysis to database: {filename}")
            
            return render_template(
                'image_analysis.html',
                analysis_result=species_info,
                species_details=species_details,
                filename=filename
            )
        except Exception as e:
            logger.error(f"Error analyzing image: {str(e)}")
            flash(f"Error analyzing image: {str(e)}", 'error')
            return redirect(url_for('index'))
    
    flash('Invalid file type. Please upload a JPG, JPEG, or PNG file.', 'error')
    return redirect(url_for('index'))

@app.route('/species/<species_name>')
def species_info(species_name):
    # First try to get species info from database
    from models import Species
    species_db = Species.query.filter_by(name=species_name).first()
    
    if species_db:
        # Convert DB species to a format compatible with the template
        species_details = {
            "name": species_db.name,
            "scientific_name": species_db.scientific_name,
            "conservation_status": species_db.conservation_status,
            "description": species_db.description,
            "habitat": species_db.habitat,
            "threats": species_db.threats.split(", ") if species_db.threats else [],
            "population": "Unknown",  # Not stored in our database
            "fun_facts": []  # Not stored in our database
        }
    else:
        # Fallback to JSON data
        species_details = utils.get_species_info(species_name)
    
    if species_details:
        return render_template('species_info.html', species=species_details)
    else:
        flash('Species information not found', 'error')
        return redirect(url_for('index'))

@app.route('/species')
def species_list():
    # Get all species from the database
    from models import Species
    all_species = Species.query.all()
    
    # Merge DB rows with curated JSON species and available training classes.
    species_by_name = {
        species.name.lower(): species
        for species in all_species
    }
    for species in utils.get_species_catalog():
        species_by_name.setdefault(species.name.lower(), species)

    all_species = sorted(species_by_name.values(), key=lambda species: species.name)
    
    return render_template('species_list.html', species_list=all_species)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(e):
    return render_template('500.html'), 500
