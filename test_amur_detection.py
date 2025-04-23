import os
import logging
from new_audio_detector import analyze_audio

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_amur_leopard_detection():
    """Test the full audio detection pipeline for Amur Leopard"""
    # Test with one of the training files
    audio_file = "datasets/audio/training/AmurLeopard/amur01.mp3"
    
    if not os.path.exists(audio_file):
        logger.error(f"Test file not found: {audio_file}")
        return
    
    logger.info(f"Testing Amur Leopard detection with file: {audio_file}")
    
    try:
        # Analyze the audio
        result = analyze_audio(audio_file)
        
        # Print the results
        logger.info("Detection Results:")
        logger.info(f"Species: {result['species']}")
        logger.info(f"Confidence: {result['confidence'] * 100:.2f}%")
        logger.info(f"Endangered: {result['endangered']}")
        logger.info(f"Conservation Status: {result['conservation_status']}")
        
        # Check if it was correctly identified
        if result['species'] == "AmurLeopard":
            logger.info("✓ Successfully identified as Amur Leopard")
        else:
            logger.warning(f"✗ Incorrectly identified as {result['species']}")
            
    except Exception as e:
        logger.error(f"Error in detection: {str(e)}")

if __name__ == "__main__":
    test_amur_leopard_detection()