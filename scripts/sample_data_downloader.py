import os
import requests
import logging
import shutil
from urllib.parse import urlparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Sample data sources (replace with real sources when available)
# These are placeholder URLs and should be replaced with real data sources
SAMPLE_DATA = {
    "images": {
        "Vaquita": [
            "https://example.com/vaquita1.jpg",
            "https://example.com/vaquita2.jpg",
        ],
        "AmurLeopard": [
            "https://example.com/amur_leopard1.jpg",
            "https://example.com/amur_leopard2.jpg",
        ],
        "Animal": [
            "https://example.com/animal1.jpg",
            "https://example.com/animal2.jpg",
        ],
        # Add more species here
    },
    "audio": {
        "Vaquita": [
            "https://example.com/vaquita_sound1.mp3",
            "https://example.com/vaquita_sound2.mp3",
        ],
        "GrayWolf": [
            "https://example.com/wolf_howl1.mp3",
            "https://example.com/wolf_howl2.mp3",
        ],
        "Animal": [
            "https://example.com/animal_sound1.mp3",
            "https://example.com/animal_sound2.mp3",
        ],
        # Add more species here
    }
}

def download_file(url, target_path):
    """Download a file from the given URL to the target path"""
    try:
        # Get filename from URL
        filename = os.path.basename(urlparse(url).path)
        file_path = os.path.join(target_path, filename)
        
        # Skip if file already exists
        if os.path.exists(file_path):
            logger.info(f"File already exists: {file_path}")
            return True
        
        # Download the file
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(file_path, 'wb') as f:
                response.raw.decode_content = True
                shutil.copyfileobj(response.raw, f)
            logger.info(f"Downloaded: {file_path}")
            return True
        else:
            logger.error(f"Failed to download {url}: {response.status_code}")
            return False
    except Exception as e:
        logger.error(f"Error downloading {url}: {str(e)}")
        return False

def download_sample_data():
    """Download sample data for training the models"""
    # Create directories if they don't exist
    for data_type in ["images", "audio"]:
        for species in SAMPLE_DATA[data_type]:
            os.makedirs(f"datasets/{data_type}/training/{species}", exist_ok=True)
    
    # Download image data
    for species, urls in SAMPLE_DATA["images"].items():
        logger.info(f"Downloading images for {species}...")
        target_dir = f"datasets/images/training/{species}"
        for url in urls:
            download_file(url, target_dir)
    
    # Download audio data
    for species, urls in SAMPLE_DATA["audio"].items():
        logger.info(f"Downloading audio for {species}...")
        target_dir = f"datasets/audio/training/{species}"
        for url in urls:
            download_file(url, target_dir)
    
    logger.info("Sample data download completed")

if __name__ == "__main__":
    logger.info("Starting sample data download")
    logger.warning(
        "NOTE: This script contains placeholder URLs. "
        "Please replace them with real data sources in the SAMPLE_DATA dictionary before running. "
        "Alternatively, manually add training data to the datasets directories."
    )
    # Uncomment the line below after adding real data sources
    # download_sample_data()