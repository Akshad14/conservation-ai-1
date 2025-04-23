import os
import shutil
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def update_detection_system():
    """Update the app to use the new trained-model-based detection system"""
    try:
        # Create models directory if it doesn't exist
        os.makedirs("models", exist_ok=True)
        
        # Backup original detectors
        if os.path.exists("image_detector.py"):
            shutil.copy("image_detector.py", "image_detector.py.bak")
            logger.info("Backed up original image_detector.py")
        
        if os.path.exists("audio_detector.py"):
            shutil.copy("audio_detector.py", "audio_detector.py.bak")
            logger.info("Backed up original audio_detector.py")
        
        # Copy new detectors to replace the old ones
        shutil.copy("new_image_detector.py", "image_detector.py")
        shutil.copy("new_audio_detector.py", "audio_detector.py")
        
        logger.info("Successfully updated detection system to use trained models")
        
        # Check if models directory is empty and inform user
        models_exist = False
        if os.path.exists("models"):
            models_exist = len(os.listdir("models")) > 0
        
        if not models_exist:
            logger.warning(
                "No trained models found in the models directory.\n"
                "Please add training data to the datasets directory and run the training scripts:\n"
                "- Add image samples to datasets/images/training/<species_name>/\n"
                "- Add audio samples to datasets/audio/training/<species_name>/\n"
                "Then run:\n"
                "- python train_image_model.py\n"
                "- python train_audio_model.py"
            )
        
        return True
    except Exception as e:
        logger.error(f"Error updating detection system: {str(e)}")
        return False

if __name__ == "__main__":
    update_detection_system()