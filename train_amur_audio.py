import os
import numpy as np
import pickle
import logging
import librosa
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
MAX_LENGTH = 3  # Reduced max audio length to 3 seconds for faster processing

def extract_audio_features(audio_path):
    """Extract audio features using librosa"""
    try:
        # Load audio file - limit to first MAX_LENGTH seconds
        y, sr = librosa.load(audio_path, sr=SR, duration=MAX_LENGTH)
        
        # Extract MFCCs (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfccs_mean = np.mean(mfccs, axis=1)
        
        # Extract spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_centroid_mean = np.mean(spectral_centroid)
        
        # Extract zero crossing rate
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
        zero_crossing_rate_mean = np.mean(zero_crossing_rate)
        
        # Simplified feature set for quicker training
        features = np.concatenate([
            mfccs_mean,
            [spectral_centroid_mean, zero_crossing_rate_mean]
        ])
        
        return features
    
    except Exception as e:
        logger.error(f"Error extracting features from {audio_path}: {str(e)}")
        raise

def train_amur_leopard_model():
    """Focus specifically on training with Amur Leopard audio files"""
    # Create model directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Define paths
    amur_dir = "datasets/audio/training/AmurLeopard"
    
    # Check if Amur Leopard audio files exist
    if not os.path.exists(amur_dir) or len(os.listdir(amur_dir)) == 0:
        logger.error(f"No Amur Leopard audio files found in {amur_dir}")
        return False
    
    # Add some other classes for comparison
    other_classes = [
        "DomesticCat", 
        "Animal", 
        "OtherAnimal"
    ]
    
    X = []
    y = []
    
    # Process Amur Leopard files first
    logger.info(f"Processing Amur Leopard audio files from {amur_dir}")
    for audio_file in os.listdir(amur_dir):
        if audio_file.lower().endswith(('.wav', '.mp3', '.ogg')):
            audio_path = os.path.join(amur_dir, audio_file)
            try:
                features = extract_audio_features(audio_path)
                X.append(features)
                y.append("AmurLeopard")
                logger.info(f"Processed {audio_file}")
            except Exception as e:
                logger.error(f"Error processing {audio_file}: {str(e)}")
    
    # Process some other classes if available
    for class_name in other_classes:
        class_dir = os.path.join("datasets/audio/training", class_name)
        if os.path.exists(class_dir):
            logger.info(f"Processing {class_name} audio files")
            for audio_file in os.listdir(class_dir):
                if audio_file.lower().endswith(('.wav', '.mp3', '.ogg')) and len(X) < 10:
                    audio_path = os.path.join(class_dir, audio_file)
                    try:
                        features = extract_audio_features(audio_path)
                        X.append(features)
                        y.append(class_name)
                    except Exception as e:
                        logger.error(f"Error processing {audio_file}: {str(e)}")
    
    # Check if we have enough data
    if len(X) == 0:
        logger.error("No audio features could be extracted. Training failed.")
        return False
    
    # Create mock data for other classes if needed
    if len(set(y)) < 2:
        logger.warning("Only one class found. Adding synthetic features for comparison.")
        # Create a simple synthetic example (different from Amur Leopard)
        X.append(np.random.rand(len(X[0])) * 0.5)
        y.append("OtherAnimal")
    
    # Convert to numpy arrays
    X = np.array(X)
    y = np.array(y)
    
    logger.info(f"Training with {len(X)} samples across {len(set(y))} classes")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Train on all data if small dataset
    if len(X) < 5:
        X_train, y_train = X, y_encoded
        X_test, y_test = X, y_encoded
    else:
        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    # Create and train the model
    model = RandomForestClassifier(n_estimators=50, random_state=42)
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

if __name__ == "__main__":
    # Train the model with focus on Amur Leopard audio
    success = train_amur_leopard_model()
    
    if success:
        logger.info("Audio model training completed successfully!")
    else:
        logger.error("Audio model training failed. Check the logs for details.")