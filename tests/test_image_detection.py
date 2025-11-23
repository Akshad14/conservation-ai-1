import os
import logging
import image_detector

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def main():
    """Test the image detection functionality with a sample file"""
    # Get available test files
    upload_dir = os.path.join("static", "uploads")
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
    
    files = os.listdir(upload_dir)
    image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print("No image files found in the uploads directory.")
        print("Please upload an image file to test the detection.")
        return
    
    # Choose a file to analyze
    test_file = image_files[0]
    file_path = os.path.join(upload_dir, test_file)
    
    print(f"Testing image detection with file: {test_file}")
    
    try:
        # Initialize the detector
        image_detector.initialize_detector()
        
        # Analyze the image
        result = image_detector.analyze_image(file_path)
        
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
        print(f"Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()