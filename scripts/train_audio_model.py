import os
import numpy as np
import pickle
import logging
import librosa
import scipy.signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
MODEL_DIR = "models"
AUDIO_MODEL_PATH = os.path.join(MODEL_DIR, "audio_classifier_model.pkl")
AUDIO_LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "audio_label_encoder.pkl")
SR = 22050  # Sample rate
MAX_LENGTH = 5  # Max audio length in seconds to analyze


def patch_scipy_for_librosa():
    """Keep Librosa 0.10 beat tracking working with SciPy versions without signal.hann."""
    if not hasattr(scipy.signal, "hann") and hasattr(scipy.signal, "windows"):
        scipy.signal.hann = scipy.signal.windows.hann

def extract_audio_features(audio_path):
    """Extract audio features using librosa"""
    try:
        patch_scipy_for_librosa()

        # Load audio file - limit to first MAX_LENGTH seconds
        y, sr = librosa.load(audio_path, sr=SR, duration=MAX_LENGTH)
        
        # Make sure audio is long enough
        if len(y) < SR * 0.5:  # At least 0.5 second
            logger.warning(f"Audio file {audio_path} too short, padding with zeros")
            y = np.pad(y, (0, SR - len(y)), 'constant')
        
        # Extract MFCCs (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_var = np.var(mfccs, axis=1)
        
        # Extract spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_centroid_mean = np.mean(spectral_centroid)
        
        # Extract zero crossing rate
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
        zero_crossing_rate_mean = np.mean(zero_crossing_rate)
        
        # Extract spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        spectral_rolloff_mean = np.mean(spectral_rolloff)
        
        # Extract chroma features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        
        # Tempo and rhythm features
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        
        # Create feature array with fixed dimensions
        # Use scalar values for individual features to keep consistent shape
        features = np.concatenate([
            mfccs_mean,                      # 13 features
            mfccs_var,                       # 13 features
            np.array([float(spectral_centroid_mean)]),   # 1 feature
            np.array([float(zero_crossing_rate_mean)]),  # 1 feature
            np.array([float(spectral_rolloff_mean)]),    # 1 feature
            np.array([float(tempo)]),                    # 1 feature
            chroma_mean                      # 12 features
        ])
        
        # Ensure all values are float and not arrays
        features = features.astype(np.float64)
        
        # Check for NaNs and replace with zeros
        features = np.nan_to_num(features)
        
        return features
    
    except Exception as e:
        logger.error(f"Error extracting features from {audio_path}: {str(e)}")
        raise

def load_audio_training_data(dataset_dir):
    """Load training audio files and extract features"""
    X = []
    y = []
    
    # Get all class folders
    class_folders = [f for f in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, f))]
    
    for class_name in class_folders:
        class_dir = os.path.join(dataset_dir, class_name)
        logger.info(f"Processing audio class: {class_name}")
        
        # Get all audio files
        audio_files = [f for f in os.listdir(class_dir) 
                      if f.lower().endswith(('.wav', '.mp3', '.ogg', '.flac', '.m4a'))]
        
        for audio_file in audio_files:
            audio_path = os.path.join(class_dir, audio_file)
            try:
                # Extract features
                features = extract_audio_features(audio_path)
                
                # Add to dataset
                X.append(features)
                y.append(class_name)
                
            except Exception as e:
                logger.error(f"Error processing {audio_path}: {str(e)}")
    
    # Convert to numpy arrays
    if len(X) > 0:
        X = np.array(X)
        y = np.array(y)
        logger.info(f"Loaded {len(X)} audio samples across {len(class_folders)} classes")
        return X, y
    else:
        logger.warning("No valid audio samples found")
        return np.array([]), np.array([])

def train_audio_model(dataset_dir):
    """Train an audio classification model on the dataset"""
    # Create model directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Load the dataset
    X, y = load_audio_training_data(dataset_dir)
    
    if len(X) == 0:
        logger.error("No training data found. Please add audio files to the dataset directories.")
        return False
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    # Create and train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    accuracy = model.score(X_test, y_test)
    logger.info(f"Audio model accuracy: {accuracy:.4f}")
    
    # Save the model and label encoder
    with open(AUDIO_MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    
    with open(AUDIO_LABEL_ENCODER_PATH, 'wb') as f:
        pickle.dump(label_encoder, f)
    
    logger.info(f"Audio model saved to {AUDIO_MODEL_PATH}")
    return True

def predict_audio(audio_path):
    """Make a prediction for a new audio file"""
    try:
        # Load the model and label encoder
        with open(AUDIO_MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        
        with open(AUDIO_LABEL_ENCODER_PATH, 'rb') as f:
            label_encoder = pickle.load(f)
        
        # Extract features
        features = extract_audio_features(audio_path)
        
        # Make prediction
        prediction = model.predict([features])[0]
        probabilities = model.predict_proba([features])[0]
        
        # Get the class name
        species = label_encoder.inverse_transform([prediction])[0]
        confidence = probabilities[prediction]
        
        # Get probability distribution
        class_names = label_encoder.classes_
        probability_distribution = {name: float(prob) for name, prob in zip(class_names, probabilities)}
        
        # Conservation statuses (could be moved to a database or config file)
        conservation_statuses = {
            "Vaquita": "Critically Endangered",
            "AmurLeopard": "Critically Endangered",
            "JavanRhino": "Critically Endangered",
            "NorthernWhiteRhino": "Critically Endangered",
            "SumatranOrangutan": "Critically Endangered",
            "DomesticCat": "Least Concern",
            "GrayWolf": "Least Concern",
            "Animal": "Not Evaluated",
            "OtherAnimal": "Not Evaluated"
        }
        
        # Format the result
        result = {
            'species': species,
            'confidence': float(confidence),
            'endangered': species not in ["DomesticCat", "GrayWolf", "Animal", "OtherAnimal"],
            'conservation_status': conservation_statuses.get(species, "Unknown"),
            'probability_distribution': probability_distribution
        }
        
        return result
    
    except Exception as e:
        logger.error(f"Error predicting audio: {str(e)}")
        raise

if __name__ == "__main__":
    # Train the model on the dataset
    dataset_dir = "datasets/audio/training"
    success = train_audio_model(dataset_dir)
    
    if success:
        logger.info("Audio model training completed successfully!")
    else:
        logger.error("Audio model training failed. Check the logs for details.")
