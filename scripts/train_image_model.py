import os
import numpy as np
import pickle
import logging
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
IMG_SIZE = 224  # Standard size for many pre-trained models
MODEL_DIR = "models"
IMAGE_MODEL_PATH = os.path.join(MODEL_DIR, "image_classifier_model.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "image_label_encoder.pkl")

def extract_features(img_array):
    """Extract features from the image array"""
    # Resize if necessary
    if img_array.shape[0] != IMG_SIZE or img_array.shape[1] != IMG_SIZE:
        img = Image.fromarray(img_array)
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img)
    
    # Extract color features
    # Mean and std for each channel
    mean_r = np.mean(img_array[:, :, 0])
    mean_g = np.mean(img_array[:, :, 1])
    mean_b = np.mean(img_array[:, :, 2])
    std_r = np.std(img_array[:, :, 0])
    std_g = np.std(img_array[:, :, 1])
    std_b = np.std(img_array[:, :, 2])
    
    # Color histograms
    hist_r, _ = np.histogram(img_array[:, :, 0], bins=10, range=(0, 256))
    hist_g, _ = np.histogram(img_array[:, :, 1], bins=10, range=(0, 256))
    hist_b, _ = np.histogram(img_array[:, :, 2], bins=10, range=(0, 256))
    
    # Normalize histograms
    hist_r = hist_r / np.sum(hist_r) if np.sum(hist_r) > 0 else hist_r
    hist_g = hist_g / np.sum(hist_g) if np.sum(hist_g) > 0 else hist_g
    hist_b = hist_b / np.sum(hist_b) if np.sum(hist_b) > 0 else hist_b
    
    # Spotted pattern detection (for leopards)
    spotted_intensity = np.mean(
        ((img_array[:, :, 0] > 170) & (img_array[:, :, 1] > 150) & (img_array[:, :, 2] > 100)) |  # Light areas
        ((img_array[:, :, 0] < 100) & (img_array[:, :, 1] < 100) & (img_array[:, :, 2] < 100))    # Dark spots
    )
    
    # Orange/tan color intensity (for cats/leopards)
    orange_intensity = np.mean(
        (img_array[:, :, 0] > 150) & 
        (img_array[:, :, 1] > 80) & 
        (img_array[:, :, 1] < 180) &
        (img_array[:, :, 2] < 120)
    )
    
    # Gray intensity (for wolves, vaquita)
    gray_intensity = np.mean(
        (img_array[:, :, 0] > 100) & (img_array[:, :, 0] < 200) &
        (img_array[:, :, 1] > 100) & (img_array[:, :, 1] < 200) &
        (img_array[:, :, 2] > 100) & (img_array[:, :, 2] < 220)
    )
    
    # Blue background (for water/ocean areas)
    blue_background = np.mean(
        (img_array[:, :, 2] > 120) & 
        (img_array[:, :, 2] > img_array[:, :, 0]) & 
        (img_array[:, :, 2] > img_array[:, :, 1])
    )
    
    # Texture features - edge density using simple gradient
    dx = np.abs(np.diff(img_array.mean(axis=2), axis=1))
    dy = np.abs(np.diff(img_array.mean(axis=2), axis=0))
    edge_density = (np.mean(dx) + np.mean(dy)) / 2
    
    # Combine all features
    features = np.concatenate([
        [mean_r, mean_g, mean_b, std_r, std_g, std_b],
        [spotted_intensity, orange_intensity, gray_intensity, blue_background, edge_density],
        hist_r, hist_g, hist_b
    ])
    
    return features

def load_training_data(dataset_dir):
    """Load training images and extract features"""
    X = []
    y = []
    
    # Get all class folders
    class_folders = [f for f in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, f))]
    
    for class_name in class_folders:
        class_dir = os.path.join(dataset_dir, class_name)
        logger.info(f"Processing class: {class_name}")
        
        # Get all image files
        image_files = [f for f in os.listdir(class_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        
        for img_file in image_files:
            img_path = os.path.join(class_dir, img_file)
            try:
                # Open and process the image
                img = Image.open(img_path).convert('RGB')
                img_array = np.array(img)
                
                # Extract features
                features = extract_features(img_array)
                
                # Add to dataset
                X.append(features)
                y.append(class_name)
                
            except Exception as e:
                logger.error(f"Error processing {img_path}: {str(e)}")
    
    # Convert to numpy arrays
    X = np.array(X)
    y = np.array(y)
    
    logger.info(f"Loaded {len(X)} samples across {len(class_folders)} classes")
    
    return X, y

def train_image_model(dataset_dir):
    """Train an image classification model on the dataset"""
    # Create model directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Load the dataset
    X, y = load_training_data(dataset_dir)
    
    if len(X) == 0:
        logger.error("No training data found. Please add images to the dataset directories.")
        return False
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )
    
    # Create and train the model
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3, weights='distance')
    )
    model.fit(X_train, y_train)
    
    # Evaluate the model
    accuracy = model.score(X_test, y_test)
    logger.info(f"Model accuracy: {accuracy:.4f}")

    # Fit the deployed model on all available samples after validation.
    model.fit(X, y_encoded)
    
    # Save the model and label encoder
    with open(IMAGE_MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    
    with open(LABEL_ENCODER_PATH, 'wb') as f:
        pickle.dump(label_encoder, f)
    
    logger.info(f"Model saved to {IMAGE_MODEL_PATH}")
    return True

def predict_image(img_path):
    """Make a prediction for a new image"""
    try:
        # Load the model and label encoder
        with open(IMAGE_MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        
        with open(LABEL_ENCODER_PATH, 'rb') as f:
            label_encoder = pickle.load(f)
        
        # Load and process the image
        img = Image.open(img_path).convert('RGB')
        img_array = np.array(img)
        
        # Extract features
        features = extract_features(img_array)
        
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
            "Tiger": "Endangered",
            "Dog": "Least Concern",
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
        logger.error(f"Error predicting image: {str(e)}")
        raise

if __name__ == "__main__":
    # Train the model on the dataset
    dataset_dir = "datasets/images/training"
    success = train_image_model(dataset_dir)
    
    if success:
        logger.info("Model training completed successfully!")
    else:
        logger.error("Model training failed. Check the logs for details.")
