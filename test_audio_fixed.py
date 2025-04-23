import os
import logging
from new_audio_detector import extract_audio_features, initialize_detector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_extract_features():
    """Test if feature extraction works properly"""
    # Test with one of the training files
    audio_file = "datasets/audio/training/AmurLeopard/amur01.mp3"
    
    if not os.path.exists(audio_file):
        logger.error(f"Test file not found: {audio_file}")
        return False
    
    try:
        # Extract features
        features = extract_audio_features(audio_file)
        logger.info(f"Feature extraction successful")
        logger.info(f"Feature vector shape: {features.shape}")
        logger.info(f"Feature vector: {features}")
        return True
    except Exception as e:
        logger.error(f"Feature extraction failed: {str(e)}")
        return False

def test_model_initialization():
    """Test if model loads properly"""
    try:
        # Initialize the model
        success = initialize_detector()
        if success:
            logger.info("Model initialization successful")
            return True
        else:
            logger.error("Model initialization failed")
            return False
    except Exception as e:
        logger.error(f"Model initialization failed with error: {str(e)}")
        return False

if __name__ == "__main__":
    # Test feature extraction
    logger.info("Testing feature extraction...")
    feature_success = test_extract_features()
    
    # Test model initialization
    logger.info("\nTesting model initialization...")
    model_success = test_model_initialization()
    
    # Overall result
    if feature_success and model_success:
        logger.info("\nAll tests passed successfully!")
    else:
        logger.error("\nSome tests failed. Check logs for details.")