import os
import sys
import logging
import json
from new_image_detector import analyze_image
from new_audio_detector import analyze_audio

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def pretty_print_result(result):
    """Pretty print the detection result"""
    print("\n" + "="*50)
    print(f"Detected Species: {result['species']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Conservation Status: {result['conservation_status']}")
    print(f"Endangered: {'Yes' if result['endangered'] else 'No'}")
    print("\nProbability Distribution:")
    
    # Sort probabilities by value in descending order
    sorted_probs = sorted(
        result['probability_distribution'].items(), 
        key=lambda x: x[1], 
        reverse=True
    )
    
    for species, prob in sorted_probs:
        print(f"  {species}: {prob:.2%}")
    print("="*50 + "\n")

def demo_image_detection(image_path):
    """Demonstrate image detection"""
    try:
        if not os.path.exists(image_path):
            logger.error(f"Image file not found: {image_path}")
            return
        
        logger.info(f"Analyzing image: {image_path}")
        result = analyze_image(image_path)
        
        pretty_print_result(result)
        return result
    
    except Exception as e:
        logger.error(f"Error in image detection demo: {str(e)}")

def demo_audio_detection(audio_path):
    """Demonstrate audio detection"""
    try:
        if not os.path.exists(audio_path):
            logger.error(f"Audio file not found: {audio_path}")
            return
        
        logger.info(f"Analyzing audio: {audio_path}")
        result = analyze_audio(audio_path)
        
        pretty_print_result(result)
        return result
    
    except Exception as e:
        logger.error(f"Error in audio detection demo: {str(e)}")

def main():
    """Main function for demo"""
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} <type> <file_path>")
        print("  <type>: 'image' or 'audio'")
        print("  <file_path>: path to the file to analyze")
        print(f"\nExample: python {sys.argv[0]} image example.jpg")
        print(f"Example: python {sys.argv[0]} audio example.mp3")
        return
    
    file_type = sys.argv[1].lower()
    file_path = sys.argv[2]
    
    if file_type == "image":
        demo_image_detection(file_path)
    elif file_type == "audio":
        demo_audio_detection(file_path)
    else:
        print(f"Invalid file type: {file_type}. Must be 'image' or 'audio'.")

if __name__ == "__main__":
    main()