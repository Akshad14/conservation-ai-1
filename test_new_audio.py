import os
import logging
import new_audio_detector
from pprint import pprint

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def main():
    """Test the audio detection functionality with sample files"""
    # Test with files in uploads directory
    upload_dir = "uploads"
    if not os.path.exists(upload_dir):
        print("Uploads directory not found")
        return
    
    # Find audio files
    files = os.listdir(upload_dir)
    audio_files = [f for f in files if f.lower().endswith(('.wav', '.mp3', '.ogg'))]
    
    if not audio_files:
        print("No audio files found in the uploads directory.")
        return
    
    # Initialize the detector
    if not new_audio_detector.initialize_detector():
        print("Failed to initialize audio detector. Make sure models are trained.")
        return
    
    print(f"Found {len(audio_files)} audio files for testing")
    
    # Test each file
    for test_file in audio_files:
        file_path = os.path.join(upload_dir, test_file)
        
        print(f"\n\nTesting audio detection with file: {test_file}")
        
        try:
            # Analyze the audio
            result = new_audio_detector.analyze_audio(file_path)
            
            # Print results
            print("\nDetection Results:")
            print(f"Species: {result['species']}")
            print(f"Confidence: {result['confidence'] * 100:.2f}%")
            print(f"Endangered: {'Yes' if result['endangered'] else 'No'}")
            print(f"Conservation Status: {result['conservation_status']}")
            
            print("\nTop 3 species probabilities:")
            sorted_probabilities = sorted(
                result['probability_distribution'].items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            for species, prob in sorted_probabilities[:3]:
                print(f"- {species}: {prob * 100:.2f}%")
            
        except Exception as e:
            print(f"Error analyzing {test_file}: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()