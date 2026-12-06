import os
import logging
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import audio_detector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Test the audio detection functionality with a sample file"""
    # Get available test files
    upload_dir = os.path.join("static", "uploads")
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
    
    files = os.listdir(upload_dir)
    audio_files = [f for f in files if f.endswith(('.wav', '.mp3', '.ogg'))]
    
    if not audio_files:
        dataset_dir = os.path.join("datasets", "audio", "training")
        for root, _, filenames in os.walk(dataset_dir):
            audio_files = [
                os.path.join(root, f)
                for f in filenames
                if f.lower().endswith(('.wav', '.mp3', '.ogg', '.flac', '.m4a'))
            ]
            if audio_files:
                break

    if not audio_files:
        print("No audio files found in uploads/ or datasets/audio/training/.")
        print("Please upload an audio file or add training samples to test detection.")
        return
    
    # Choose a file to analyze
    test_file = audio_files[0]
    file_path = test_file if os.path.dirname(test_file) else os.path.join(upload_dir, test_file)
    
    print(f"Testing audio detection with file: {test_file}")
    
    try:
        # Initialize the detector
        audio_detector.initialize_detector()
        
        # Analyze the audio
        result = audio_detector.analyze_audio(file_path)
        
        # Print results
        print("\nDetection Results:")
        print(f"Species: {result['species']}")
        print(f"Confidence: {result['confidence'] * 100:.2f}%")
        print(f"Endangered: {'Yes' if result['endangered'] else 'No'}")
        print(f"Conservation Status: {result['conservation_status']}")
        
        if result.get('gunshot_detected'):
            print(f"Gunshot detected at {result['gunshot_timestamp']:.2f} seconds")
        
        print("\nTop 3 species probabilities:")
        sorted_probabilities = sorted(
            result['probability_distribution'].items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        for species, prob in sorted_probabilities[:3]:
            print(f"- {species}: {prob * 100:.2f}%")
        
    except Exception as e:
        print(f"Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
