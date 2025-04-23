import os
import logging
from new_audio_detector import analyze_audio

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_amur_leopard_audio():
    """Test the Amur Leopard audio detection"""
    # Get the Amur Leopard audio files
    amur_dir = "datasets/audio/training/AmurLeopard"
    
    if not os.path.exists(amur_dir):
        logger.error(f"Directory not found: {amur_dir}")
        return
    
    # Test each file
    audio_files = [f for f in os.listdir(amur_dir) if f.lower().endswith(('.wav', '.mp3', '.ogg'))]
    
    if not audio_files:
        logger.error(f"No audio files found in {amur_dir}")
        return
    
    logger.info(f"Testing {len(audio_files)} Amur Leopard audio files")
    
    for audio_file in audio_files:
        audio_path = os.path.join(amur_dir, audio_file)
        
        try:
            # Analyze the audio
            result = analyze_audio(audio_path)
            
            # Check if it was correctly identified
            is_correct = result['species'] == "AmurLeopard"
            
            logger.info(f"File: {audio_file}")
            logger.info(f"Detected: {result['species']}")
            logger.info(f"Confidence: {result['confidence'] * 100:.2f}%")
            logger.info(f"Correct: {'Yes' if is_correct else 'No'}")
            logger.info("---")
            
        except Exception as e:
            logger.error(f"Error analyzing {audio_file}: {str(e)}")

if __name__ == "__main__":
    test_amur_leopard_audio()