# Endangered Species Conservation Technology Platform

This sophisticated conservation technology platform leverages machine learning to detect, track, and engage users in protecting endangered wildlife through innovative audio and visual analysis technologies.

## Demo
![Platform Demo](https://replit.com/badge/github/yourusername/conservation-platform)

## Table of Contents
- [Overview](#overview)
- [Technologies Used](#technologies-used)
- [Key Features](#key-features)
- [Focused Species](#focused-species)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Overview
This platform provides conservationists, researchers, and wildlife enthusiasts with tools to identify endangered species from images and audio recordings. It combines machine learning techniques with a user-friendly web interface to make conservation technology accessible to everyone.

## Technologies Used
- **Backend**
  - Python 3.11+
  - Flask web framework
  - PostgreSQL database
  - SQLAlchemy ORM
  - Gunicorn WSGI server

- **Machine Learning**
  - Scikit-learn for classification models
  - NumPy for numerical processing
  - Librosa for audio feature extraction
  - TensorFlow for advanced model capabilities
  - Pillow for image processing

- **Frontend**
  - HTML/CSS/JavaScript
  - Bootstrap for responsive design
  - Chart.js for data visualization
  - Font Awesome for icons

## Key Features
- **Audio Analysis System**: Identifies species from audio recordings with up to 85% accuracy
- **Image Recognition System**: Detects and classifies animal species from photographs
- **Species Database**: Comprehensive information about conservation status, habitat, and threats
- **Detection History**: Tracks all uploads and analyses over time
- **Interactive Visualizations**: Displays probability distributions for species identification
- **Responsive Design**: Works on mobile, tablet, and desktop devices

## Focused Species
This platform specializes in detecting and tracking five critically endangered species:
1. **Vaquita** - The world's most rare marine mammal
2. **Amur Leopard** - One of the world's most endangered big cats
3. **Javan Rhino** - The most threatened of the five rhino species
4. **Northern White Rhino** - Functionally extinct in the wild
5. **Sumatran Orangutan** - Critically endangered great ape

Additionally, it can identify common species like Domestic Cat and Gray Wolf for comparison.

## Project Structure
```
conservation-platform/
├── app.py              # Main Flask application
├── main.py             # Entry point for the application
├── models.py           # Database models
├── new_audio_detector.py  # Audio analysis system
├── new_image_detector.py  # Image analysis system
├── utils.py            # Utility functions
├── populate_species_db.py  # Database population script
├── train_audio_model.py  # Script to train the audio model
├── train_image_model.py   # Script to train the image model
├── datasets/           # Training data for ML models
├── models/             # Trained ML models
├── static/             # Static files (CSS, JS, etc.)
│   ├── css/            # Stylesheets
│   ├── js/             # JavaScript files
│   └── img/            # Images and icons
├── templates/          # HTML templates
├── uploads/            # User uploaded files
└── instance/           # Instance-specific data
```

## How It Works
This platform uses machine learning models trained on images and sounds of various animal species. The models extract features from uploaded files and predict which species they belong to.

### Image Detection
The image detector extracts features such as:
- Color distributions
- Texture patterns
- Edge density
- Spotted pattern detection
- Shape analysis

### Audio Detection
The audio detector extracts features such as:
- Mel-frequency cepstral coefficients (MFCCs)
- Spectral centroid
- Zero crossing rate
- Spectral rolloff
- Tempo and rhythm

## Installation and Setup

### Prerequisites
- Python 3.11 or higher
- PostgreSQL database
- pip (Python package manager)
- Git

### Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/conservation-platform.git
   cd conservation-platform
   ```

2. **Set up a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r project_dependencies.txt
   ```

4. **Set up the PostgreSQL database**
   ```bash
   # Create a database
   createdb conservation_db
   
   # Set environment variables for database connection
   export DATABASE_URL="postgresql://username:password@localhost/conservation_db"
   export FLASK_SECRET_KEY="your-secret-key"
   ```

5. **Initialize the database**
   ```bash
   # This will create the tables and load initial data
   python populate_species_db.py
   ```

6. **Download sample data (optional)**
   ```bash
   python sample_data_downloader.py
   ```

7. **Train the models (optional)**
   ```bash
   python train_audio_model.py
   python train_image_model.py
   ```

## Running the Application

### Local Development
```bash
# Development mode with debugging
flask run --host=0.0.0.0 --port=5000
```

### Production Deployment
```bash
# Using Gunicorn for production
gunicorn --bind 0.0.0.0:5000 --workers=4 main:app
```

### Testing
```bash
# Test the audio detection
python test_audio_detection.py

# Test the image detection
python test_image_detection.py
```

## API Documentation

### Audio Analysis Endpoint
```
POST /upload_audio
Content-Type: multipart/form-data
```

### Image Analysis Endpoint
```
POST /upload_image
Content-Type: multipart/form-data
```

### Species Information Endpoint
```
GET /species/<species_name>
```

## Contributing
To contribute to this project, you can:
1. Add more training data for better model accuracy
2. Enhance the feature extraction techniques
3. Improve the web interface
4. Add support for additional endangered species

## License
This project is licensed under the MIT License.

## Acknowledgements
- Thanks to all conservationists working to protect endangered species
- Special thanks to wildlife photographers and sound recordists who provide data
- Appreciation to the machine learning community for developing techniques that help conservation efforts