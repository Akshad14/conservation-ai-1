import os
import logging
import new_image_detector
from pprint import pprint

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def main():
    """Test the image detection functionality with sample files"""
    # Test with files in uploads directory
    upload_dir = "uploads"
    if not os.path.exists(upload_dir):
        print("Uploads directory not found")
        return
    
    # Find image files
    files = os.listdir(upload_dir)
    image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print("No image files found in the uploads directory.")
        return
    
    # Initialize the detector
    if not new_image_detector.initialize_detector():
        print("Failed to initialize image detector. Make sure models are trained.")
        return
    
    print(f"Found {len(image_files)} image files for testing")
    
    # Test each file
    for test_file in image_files:
        file_path = os.path.join(upload_dir, test_file)
        
        print(f"\n\nTesting image detection with file: {test_file}")
        
        try:
            # Analyze the image
            result = new_image_detector.analyze_image(file_path)
            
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