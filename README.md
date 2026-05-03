p# Endangered Species Conservation Technology Platform

This sophisticated conservation technology platform leverages machine learning to detect, track, and engage users in protecting endangered wildlife through innovative audio and visual analysis technologies.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/flask-3.1.0-green.svg)](https://flask.palletsprojects.com/)
[![PostgreSQL](https://img.shields.io/badge/postgresql-latest-blue.svg)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Table of Contents
- [Overview](#overview)
- [Technologies Used](#technologies-used)
- [Key Features](#key-features)
- [Focused Species](#focused-species)
- [Project Structure](#project-structure)
- [File Structure Explanation](#file-structure-explanation)
- [How It Works](#how-it-works)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Testing the Application](#testing-the-application)
- [API Documentation](#api-documentation)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Overview
This platform provides conservationists, researchers, and wildlife enthusiasts with tools to identify endangered species from images and audio recordings. It combines machine learning techniques with a user-friendly web interface to make conservation technology accessible to everyone.

**Live Demo Features:**
- Upload audio recordings to identify species by sound
- Upload images to detect and classify animal species
- View probability distributions and confidence scores
- Access comprehensive species information database
- Track detection history and analytics

## Technologies Used
- **Backend**
  - Python 3.11+
  - Flask 3.1.0 (Web framework)
  - PostgreSQL (Database)
  - SQLAlchemy 2.0.40 (ORM)
  - Gunicorn 23.0.0 (WSGI server)

- **Machine Learning**
  - Scikit-learn 1.6.1 (Classification models - RandomForest)
  - NumPy 2.2.5 (Numerical processing)
  - Librosa 0.11.0 (Audio feature extraction)
  - TensorFlow 2.14.0 (Advanced model capabilities)
  - Pillow 11.2.1 (Image processing)

- **Frontend**
  - HTML5/CSS3/JavaScript (ES6+)
  - Bootstrap 5.3.0 (Responsive design)
  - Chart.js (Data visualization)
  - Font Awesome 6.0 (Icons)

## Key Features
- **Audio Analysis System**: Identifies species from audio recordings with up to 85% accuracy
  - MFCC-based feature extraction
  - Spectral analysis (centroid, rolloff, zero-crossing rate)
  - Tempo and rhythm detection
  
- **Image Recognition System**: Detects and classifies animal species from photographs
  - Color distribution analysis
  - Texture and edge detection
  - Spotted pattern recognition
  - Custom feature engineering
  
- **Species Database**: Comprehensive information about conservation status, habitat, and threats
  - PostgreSQL database with SQLAlchemy ORM
  - Real-time species information lookup
  - Conservation status tracking
  
- **Detection History**: Tracks all uploads and analyses over time
  - User upload tracking
  - Confidence score logging
  - JSON-based result storage
  
- **Interactive Visualizations**: Displays probability distributions for species identification
  - Chart.js powered graphs
  - Real-time confidence scoring
  - Multi-species comparison
  
- **Responsive Design**: Works seamlessly on mobile, tablet, and desktop devices
  - Bootstrap 5 responsive framework
  - Mobile-first approach
  - Cross-browser compatibility

##  Focused Species
This platform specializes in detecting and tracking five critically endangered species:

| Species | Scientific Name | Status | Population |
|---------|----------------|--------|------------|
|  **Vaquita** | *Phocoena sinus* | Critically Endangered | < 10 individuals |
|  **Amur Leopard** | *Panthera pardus orientalis* | Critically Endangered | < 100 individuals |
|  **Javan Rhino** | *Rhinoceros sondaicus* | Critically Endangered | < 80 individuals |
|  **Northern White Rhino** | *Ceratotherium simum cottoni* | Critically Endangered | 2 individuals |
|  **Sumatran Orangutan** | *Pongo abelii* | Critically Endangered | < 14,000 individuals |

**Common Species for Comparison:**
-  **Domestic Cat** (*Felis catus*) - Least Concern
-  **Gray Wolf** (*Canis lupus*) - Least Concern

## Project Structure
```
ConservationAI-Endangered-Species-Detection/
│
├── Core Application Files
│   ├── app.py                      # Main Flask application with routes
│   ├── main.py                     # Application entry point
│   ├── models.py                   # SQLAlchemy database models
│   └── .env                        # Environment variables (not in repo)
│
├── Machine Learning Components
│   ├── new_audio_detector.py       # Audio classification system
│   └── new_image_detector.py       # Image classification system
│
├── Utility & Setup Scripts
│   ├── utils.py                    # Helper functions
│   ├── requirements.txt            # Python dependencies
│   └── scripts/                    # Utility scripts (organized)
│       ├── train_audio_model.py    # Audio model training script
│       ├── train_image_model.py    # Image model training script
│       ├── populate_species_db.py  # Database initialization
│       └── sample_data_downloader.py # Sample data download utility
│
├── Data & Models
│   ├── datasets/                   # Training data
│   │   ├── audio/training/         # Audio samples by species
│   │   └── images/training/        # Image samples by species
│   ├── models/                     # Trained ML models (.pkl files)
│   │   ├── audio_classifier_model.pkl
│   │   ├── audio_label_encoder.pkl
│   │   ├── image_classifier_model.pkl
│   │   └── image_label_encoder.pkl
│   └── instance/                   # Instance-specific data
│       └── conservation.db         # SQLite database (development)
│
├── Frontend Assets
│   ├── static/
│   │   ├── css/                    # Stylesheets
│   │   │   └── custom.css
│   │   ├── js/                     # JavaScript files
│   │   │   └── main.js
│   │   └── data/                   # Static data files
│   │       └── endangered_species.json
│   └── templates/                  # HTML templates
│       ├── layout.html             # Base template
│       ├── index.html              # Home page
│       ├── audio_analysis.html     # Audio results page
│       ├── image_analysis.html     # Image results page
│       ├── species_info.html       # Species details page
│       ├── species_list.html       # Species listing page
│       ├── detection_history.html  # Upload history page
│       ├── 404.html                # 404 error page
│       └── 500.html                # 500 error page
│
├── User Uploads
│   └── uploads/                    # User-uploaded files
│
├── Testing Files
│   └── tests/                      # Organized test files
│       ├── test_audio_detection.py
│       └── test_image_detection.py
│
└── Documentation
    ├── README.md                   # This file
    └── pyproject.toml              # Project configuration
```

## File Structure Explanation

### Core Application Files

#### `app.py` - Main Flask Application
The heart of the web application containing:
- Flask app initialization and configuration
- Database setup (SQLAlchemy with PostgreSQL)
- Route definitions for all endpoints:
  - `/` - Home page
  - `/upload_audio` - Audio file upload and analysis
  - `/upload_image` - Image file upload and analysis
  - `/species/<name>` - Species information pages
  - `/species` - Species listing
  - `/detection_history` - Upload history
- File upload handling and validation
- Error handlers (404, 500)

**Key Features:**
- Environment variable configuration
- Database session management
- Secure file upload with validation
- JSON serialization for ML results
- Flash messaging for user feedback

#### `main.py` - Entry Point
Simple entry point that:
- Imports the Flask app
- Runs the application on port 8000
- Enables debug mode for development

#### `models.py` - Database Models
SQLAlchemy ORM models:
- **User**: User accounts (with Flask-Login support)
  - Fields: id, username, email, password_hash, created_at
  - Relationships: One-to-Many with uploads
  
- **Upload**: Detection records
  - Fields: id, user_id, filename, file_type, uploaded_at, detection_result, species_detected, confidence_score
  - Stores JSON-encoded ML results
  
- **Species**: Species information database
  - Fields: id, name, scientific_name, conservation_status, description, habitat, threats, created_at, updated_at

### Machine Learning Components

#### `new_audio_detector.py` - Audio Classification
Audio analysis system using:
- **Librosa** for audio processing
- **Feature Extraction:**
  - MFCCs (13 coefficients + mean/variance)
  - Spectral centroid
  - Zero-crossing rate
  - Spectral rolloff
  - Chroma features (12 values)
  - Tempo detection
- **RandomForest Classifier** for predictions
- **Filename-based heuristics** for improved accuracy

**Key Functions:**
- `extract_audio_features()` - Extracts 42 audio features
- `initialize_detector()` - Loads trained model
- `analyze_audio()` - Main analysis function

#### `new_image_detector.py` - Image Classification
Image analysis system using:
- **PIL (Pillow)** for image processing
- **Feature Extraction:**
  - Color statistics (mean, std for RGB)
  - Color histograms (10 bins per channel)
  - Spotted pattern detection
  - Orange/tan color intensity (for cats/leopards)
  - Gray intensity (for wolves)
  - Blue background detection (for marine animals)
  - Edge density (texture features)
- **RandomForest Classifier** for predictions

**Key Functions:**
- `extract_features()` - Extracts 44 image features
- `initialize_detector()` - Loads trained model
- `analyze_image()` - Main analysis function

#### `train_audio_model.py` - Audio Model Training
Training script that:
- Loads audio samples from `datasets/audio/training/`
- Extracts features from each audio file
- Trains RandomForest classifier (100 estimators)
- Performs train/test split (80/20)
- Saves model and label encoder as pickle files
- Reports accuracy and per-class metrics

Located in: `scripts/train_audio_model.py`

#### `train_image_model.py` - Image Model Training
Training script that:
- Loads image samples from `datasets/images/training/`
- Extracts features from each image
- Trains RandomForest classifier (100 estimators)
- Performs train/test split (80/20)
- Saves model and label encoder as pickle files
- Reports accuracy and per-class metrics

Located in: `scripts/train_image_model.py`

### Utility Files

#### `utils.py` - Helper Functions
Utility functions for:
- `load_species_data()` - Loads JSON species information
- `get_species_info()` - Retrieves species details with fallback
- `format_confidence()` - Formats confidence as percentage
- `get_conservation_status_badge_class()` - Bootstrap badge color mapping

#### `populate_species_db.py` - Database Population
Initialization script that:
- Loads species data from JSON
- Clears existing database records
- Populates Species table with:
  - 5 critically endangered species
  - 2 common species for comparison
- Commits changes to PostgreSQL database

Located in: `scripts/populate_species_db.py`

### Frontend Components

#### Templates (Jinja2)
- **layout.html** - Base template with:
  - Bootstrap 5 navbar
  - Alert banner for conservation awareness
  - Footer with links
  - Common CSS/JS includes
  
- **index.html** - Home page with:
  - Hero section
  - Feature cards
  - Upload forms (audio & image)
  - Statistics counters
  
- **audio_analysis.html / image_analysis.html** - Results pages with:
  - Detection results
  - Confidence scores
  - Probability distribution charts
  - Species information cards
  
- **species_info.html** - Detailed species information
- **species_list.html** - All species listing
- **detection_history.html** - Upload history table

#### Static Assets
- **custom.css** - Custom styling for:
  - Gradient effects
  - Card animations
  - Conservation-themed colors
  - Responsive layouts
  
- **main.js** - JavaScript for:
  - Form validation
  - File upload previews
  - Chart.js visualizations
  - Interactive elements

### Configuration Files

#### `pyproject.toml`
Modern Python project configuration with:
- Project metadata
- Python version requirement (3.11+)
- Dependency specifications
- Used by `uv` package manager

#### `requirements.txt`
Traditional pip requirements file with pinned versions

#### `.env` (Not in repository)
Environment variables:
```env
DATABASE_URL=postgresql://username:password@localhost/conservation_db
FLASK_SECRET_KEY=your-secret-key-here
```

## How It Works
This platform uses machine learning models trained on images and sounds of various animal species. The models extract features from uploaded files and predict which species they belong to.

### Audio Detection Pipeline
```
Audio File Upload
    ↓
Load with Librosa (22050 Hz, 3-5 seconds)
    ↓
Feature Extraction (42 features):
├── MFCCs (13 mean + 13 variance)
├── Spectral Centroid (1)
├── Zero Crossing Rate (1)
├── Spectral Rolloff (1)
├── Chroma Features (12)
└── Tempo (1)
    ↓
RandomForest Classifier (100 trees)
    ↓
Species Prediction + Confidence Score
    ↓
Results Display with Probability Distribution
```

**Audio Features Explained:**
- **MFCCs**: Capture the spectral envelope and timbre of the sound
- **Spectral Centroid**: Indicates the "brightness" of the sound
- **Zero Crossing Rate**: Measures the noisiness and percussiveness
- **Spectral Rolloff**: Frequency below which 85% of the spectrum's energy lies
- **Chroma Features**: Represent the pitch class distribution
- **Tempo**: Beats per minute for rhythm analysis

###  Image Detection Pipeline
```
Image File Upload
    ↓
Load with PIL and Resize to 224x224
    ↓
Feature Extraction (44 features):
├── Color Statistics (6: RGB mean/std)
├── Color Histograms (30: 10 bins × 3 channels)
├── Spotted Pattern Detection (1)
├── Orange/Tan Intensity (1)
├── Gray Intensity (1)
├── Blue Background (1)
└── Edge Density (1)
    ↓
RandomForest Classifier (100 trees)
    ↓
Species Prediction + Confidence Score
    ↓
Results Display with Probability Distribution
```

**Image Features Explained:**
- **Color Statistics**: Mean and standard deviation for each RGB channel
- **Color Histograms**: Distribution of pixel intensities (normalized)
- **Spotted Pattern Detection**: Identifies high-contrast patterns (for leopards)
- **Orange/Tan Intensity**: Detects cat/leopard coloring
- **Gray Intensity**: Identifies gray tones (wolves, marine mammals)
- **Blue Background**: Detects water/ocean environments
- **Edge Density**: Texture analysis using image gradients

##  Installation and Setup

### Prerequisites
Before starting, ensure you have the following installed:

- **Python 3.11 or higher** - [Download Python](https://www.python.org/downloads/)
- **PostgreSQL** - [Download PostgreSQL](https://www.postgresql.org/download/)
- **Git** - [Download Git](https://git-scm.com/downloads/)
- **pip** (comes with Python)

### Step-by-Step Installation Guide

#### Step 1: Clone the Repository
```bash
# Clone the repository
git clone https://github.com/navingohite/ConservationAI-Endangered-Species-Detection.git

# Navigate to the project directory
cd ConservationAI-Endangered-Species-Detection
```

#### Step 2: Set Up Python Virtual Environment (Recommended)
```bash
# Create a virtual environment
python3.11 -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

#### Step 3: Install Python Dependencies
```bash
# Upgrade pip to the latest version
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt

# This will install:
# - Flask and related packages
# - SQLAlchemy and database drivers
# - Machine learning libraries (scikit-learn, numpy)
# - Audio processing (librosa)
# - Image processing (Pillow)
# - TensorFlow
# - And all other dependencies
```

**Note:** Installation may take 5-10 minutes depending on your internet speed and system.

#### Step 4: Set Up PostgreSQL Database
```bash
# Start PostgreSQL service (macOS with Homebrew)
brew services start postgresql@14

# Or on Linux
sudo systemctl start postgresql

# Create the database
createdb conservation_db

# Verify database creation
psql -l | grep conservation_db
```

**Alternative:** If you encounter issues with `createdb`, use psql:
```bash
psql postgres
CREATE DATABASE conservation_db;
\q
```

#### Step 5: Configure Environment Variables
Create a `.env` file in the project root directory:

```bash
# Create .env file
touch .env

# Open in your preferred editor
nano .env
```

Add the following configuration (replace with your actual credentials):
```env
# Database Configuration
DATABASE_URL=postgresql://your_username:your_password@localhost/conservation_db

# Flask Configuration
FLASK_SECRET_KEY=your-secret-key-here

# Optional: Session Configuration
SESSION_SECRET=your-session-secret-here
```

**To generate a secure secret key:**
```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

**Example `.env` file:**
```env
DATABASE_URL=postgresql://navingohite:navingo123@localhost/conservation_db
FLASK_SECRET_KEY=c3dca6758c1632d5cd62d96700801b39225534ec4edff133e822cfdd80d1b104
```

#### Step 6: Initialize the Database
```bash
# Populate the database with species information
python scripts/populate_species_db.py
```

**Expected output:**
```
INFO:__main__:Starting species database population
INFO:__main__:Loaded 7 species from JSON file
INFO:__main__:Cleared existing species data
INFO:__main__:Added species: Vaquita
INFO:__main__:Added species: Amur Leopard
INFO:__main__:Added species: Javan Rhino
INFO:__main__:Added species: Northern White Rhino
INFO:__main__:Added species: Sumatran Orangutan
INFO:__main__:Added species: Domestic Cat
INFO:__main__:Added species: Gray Wolf
INFO:__main__:Species database population completed successfully
```

#### Step 7: Verify Trained Models
The repository should include pre-trained models in the `models/` directory:
```bash
# Check if models exist
ls -la models/

# You should see:
# - audio_classifier_model.pkl
# - audio_label_encoder.pkl
# - image_classifier_model.pkl
# - image_label_encoder.pkl
```

**If models are missing**, train them manually (optional):
```bash
# Train audio model (requires audio samples in datasets/audio/training/)
python scripts/train_audio_model.py

# Train image model (requires images in datasets/images/training/)
python scripts/train_image_model.py
```

**Note:** Training requires training data in the `datasets/` folder.

#### Step 8: Create Required Directories
```bash
# Create uploads directory if it doesn't exist
mkdir -p uploads

# Verify directory structure
ls -la
```

---

##  Running the Application

### Quick Start
```bash
# Make sure you're in the project directory
cd ConservationAI-Endangered-Species-Detection

# Activate virtual environment (if not already activated)
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows

# Run the application
python main.py
```

The application will start on **http://127.0.0.1:8000**

**Expected output:**
```
INFO:app:Using database URL: postgresql://navingohite:navingo123@localhost/conservation_db
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on all addresses (0.0.0.0)
 * Running on http://127.0.0.1:8000
 * Running on http://192.168.1.33:8000
INFO:werkzeug:Press CTRL+C to quit
```

### Access the Application

Open your web browser and navigate to:
- **Local:** http://127.0.0.1:8000
- **Network:** http://localhost:8000

### Alternative: Using Flask CLI
```bash
# Set Flask app environment variable
export FLASK_APP=app.py

# Run with Flask development server
flask run --host=0.0.0.0 --port=8000

# Or with custom host and port
flask run --host=127.0.0.1 --port=5000
```

### Production Deployment (Using Gunicorn)
For production environments, use Gunicorn WSGI server:

```bash
# Install Gunicorn (already in requirements.txt)
pip install gunicorn

# Run with Gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app:app

# Options explained:
# -w 4          : 4 worker processes
# -b 0.0.0.0:8000 : Bind to all interfaces on port 8000
# app:app       : module_name:application_name
```

**Advanced Gunicorn configuration:**
```bash
# With more options
gunicorn -w 4 \
  -b 0.0.0.0:8000 \
  --timeout 120 \
  --access-logfile logs/access.log \
  --error-logfile logs/error.log \
  --log-level info \
  app:app
```

### Stopping the Application
- Press `CTRL+C` in the terminal where the app is running
- Or kill the process:
  ```bash
  # Find the process
  lsof -i :8000
  
  # Kill it
  kill -9 <PID>
  ```

---

##  Testing the Application

### Manual Testing via Web Interface

1. **Navigate to the home page:** http://127.0.0.1:8000
2. **Test Audio Detection:**
   - Click on the "Audio Analysis" tab
   - Upload a `.wav`, `.mp3`, or `.ogg` file
   - View the detection results with confidence scores
   
3. **Test Image Detection:**
   - Click on the "Image Analysis" tab
   - Upload a `.jpg`, `.jpeg`, or `.png` file
   - View the detection results with probability distribution
   
4. **Browse Species Information:**
   - Navigate to "Species Database"
   - Click on any species to view detailed information
   
5. **View Detection History:**
   - Navigate to "Detection Log"
   - See all previous uploads and analysis results

### Automated Testing Scripts

#### Test Audio Detection
```bash
# Run audio detection test
python test_audio_detection.py

# Test specific audio file
python test_amur_audio.py
```

#### Test Image Detection
```bash
# Run image detection test
python test_image_detection.py

# Test Amur leopard detection
python test_amur_detection.py
```

### Sample Test Files
The `uploads/` directory contains sample files for testing:

**Audio Files:**
- `amur01.mp3` - Amur leopard sounds
- `amur002.mp3` - More leopard audio
- `mixkit-wolves-pack-howling-1776.wav` - Wolf howling
- Various cat meow sounds

**Image Files:**
- Multiple screenshot samples for testing image detection

### Unit Testing (Optional)
```bash
# Install pytest if not already installed
pip install pytest

# Run tests (if test suite exists)
pytest tests/

# Run with coverage
pytest --cov=. tests/
```

---

##  API Documentation
##  API Documentation

### Endpoints Overview

| Method | Endpoint | Description | Content-Type |
|--------|----------|-------------|--------------|
| GET | `/` | Home page | text/html |
| POST | `/upload_audio` | Upload and analyze audio | multipart/form-data |
| POST | `/upload_image` | Upload and analyze image | multipart/form-data |
| GET | `/species/<name>` | Get species information | application/json |
| GET | `/species` | List all species | text/html |
| GET | `/detection_history` | View upload history | text/html |
| GET | `/uploads/<filename>` | Serve uploaded files | * |

### Audio Analysis Endpoint

**URL:** `/upload_audio`  
**Method:** `POST`  
**Content-Type:** `multipart/form-data`

**Request Parameters:**
```
audio_file: File (required)
  - Formats: .wav, .mp3, .ogg
  - Max size: 16MB
```

**Example Request (cURL):**
```bash
curl -X POST http://127.0.0.1:8000/upload_audio \
  -F "audio_file=@/path/to/animal_sound.mp3"
```

**Example Request (Python):**
```python
import requests

url = "http://127.0.0.1:8000/upload_audio"
files = {'audio_file': open('animal_sound.mp3', 'rb')}
response = requests.post(url, files=files)
print(response.text)
```

**Response:**
HTML page with detection results including:
- Species name
- Confidence score (0-1)
- Conservation status
- Probability distribution for all classes
- Species information

### Image Analysis Endpoint

**URL:** `/upload_image`  
**Method:** `POST`  
**Content-Type:** `multipart/form-data`

**Request Parameters:**
```
image_file: File (required)
  - Formats: .jpg, .jpeg, .png
  - Max size: 16MB
```

**Example Request (cURL):**
```bash
curl -X POST http://127.0.0.1:8000/upload_image \
  -F "image_file=@/path/to/animal_photo.jpg"
```

**Example Request (Python):**
```python
import requests

url = "http://127.0.0.1:8000/upload_image"
files = {'image_file': open('animal_photo.jpg', 'rb')}
response = requests.post(url, files=files)
print(response.text)
```

**Response:**
HTML page with detection results including:
- Species name
- Confidence score (0-1)
- Conservation status
- Probability distribution for all classes
- Species information

### Species Information Endpoint

**URL:** `/species/<species_name>`  
**Method:** `GET`

**Example Request:**
```bash
curl http://127.0.0.1:8000/species/Amur%20Leopard
```

**Response:**
HTML page with detailed species information:
- Scientific name
- Conservation status
- Population estimates
- Habitat description
- Threats
- Fun facts

### Species List Endpoint

**URL:** `/species`  
**Method:** `GET`

**Example Request:**
```bash
curl http://127.0.0.1:8000/species
```

**Response:**
HTML page listing all species in the database with:
- Species names
- Conservation status badges
- Links to detailed information

---

##  Troubleshooting

### Common Issues and Solutions

#### 1. Database Connection Error
**Error:**
```
sqlalchemy.exc.OperationalError: could not connect to server: Connection refused
```

**Solution:**
```bash
# Check if PostgreSQL is running
brew services list | grep postgresql
# or
sudo systemctl status postgresql

# Start PostgreSQL
brew services start postgresql@14
# or
sudo systemctl start postgresql

# Verify connection
psql -U your_username -d conservation_db
```

#### 2. Port Already in Use
**Error:**
```
OSError: [Errno 48] Address already in use
```

**Solution:**
```bash
# Find process using port 8000
lsof -i :8000

# Kill the process
kill -9 <PID>

# Or use a different port in main.py
# Change: app.run(host="0.0.0.0", port=8000, debug=True)
# To:     app.run(host="0.0.0.0", port=5001, debug=True)
```

#### 3. Module Not Found Error
**Error:**
```
ModuleNotFoundError: No module named 'flask'
```

**Solution:**
```bash
# Ensure virtual environment is activated
source venv/bin/activate

# Reinstall requirements
pip install -r requirements.txt

# Verify installation
pip list | grep Flask
```

#### 4. Trained Models Missing
**Error:**
```
WARNING:new_audio_detector:Trained audio models not found
```

**Solution:**
```bash
# Check if models exist
ls -la models/

# If missing, train them
python scripts/train_audio_model.py
python scripts/train_image_model.py

# Or download pre-trained models (if available)
```

#### 5. Permission Denied on Uploads
**Error:**
```
PermissionError: [Errno 13] Permission denied: 'uploads/'
```

**Solution:**
```bash
# Create uploads directory with proper permissions
mkdir -p uploads
chmod 755 uploads

# Or change ownership
sudo chown -R $USER:$USER uploads/
```

#### 6. Librosa Installation Issues (macOS)
**Error:**
```
ERROR: Failed building wheel for numba
```

**Solution:**
```bash
# Install system dependencies
brew install llvm@11

# Install with specific numpy version
pip install numpy==1.23.5
pip install librosa

# Or use conda
conda install -c conda-forge librosa
```

#### 7. Environment Variables Not Loading
**Error:**
```
KeyError: 'DATABASE_URL'
```

**Solution:**
```bash
# Ensure .env file exists
ls -la .env

# Install python-dotenv
pip install python-dotenv

# Verify .env is being loaded in app.py
# Should have: from dotenv import load_dotenv
#              load_dotenv()
```

#### 8. Database Migration Issues
**Error:**
```
sqlalchemy.exc.ProgrammingError: relation "species" does not exist
```

**Solution:**
```bash
# Reinitialize database
python scripts/populate_species_db.py

# Or manually create tables
python -c "from app import app, db; app.app_context().push(); db.create_all()"
```

### Getting Help

If you encounter issues not covered here:

1. **Check logs:**
   ```bash
   # Enable debug mode
   export FLASK_DEBUG=1
   python main.py
   ```

2. **Verify Python version:**
   ```bash
   python --version  # Should be 3.11+
   ```

3. **Check database connectivity:**
   ```bash
   psql $DATABASE_URL
   ```

4. **Review error messages** in the terminal output

5. **Open an issue** on GitHub with:
   - Error message
   - Steps to reproduce
   - System information (OS, Python version)
   - Relevant logs

---

##  Contributing

We welcome contributions to improve this conservation technology platform!

### How to Contribute

1. **Fork the repository**
   ```bash
   # Click "Fork" on GitHub, then clone your fork
   git clone https://github.com/YOUR_USERNAME/ConservationAI-Endangered-Species-Detection.git
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```

3. **Make your changes**
   - Add new features
   - Fix bugs
   - Improve documentation
   - Enhance ML models

4. **Test your changes**
   ```bash
   # Run existing tests
   python test_audio_detection.py
   python test_image_detection.py
   
   # Test the web interface
   python main.py
   ```

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add amazing feature"
   ```

6. **Push to your fork**
   ```bash
   git push origin feature/amazing-feature
   ```

7. **Create a Pull Request**
   - Go to GitHub
   - Click "New Pull Request"
   - Describe your changes
   - Submit for review

### Contribution Ideas

-  **Improve UI/UX**: Enhance the web interface design
-  **Better ML Models**: Implement CNN, transfer learning, or ensemble methods
-  **Add Analytics**: Create dashboards for detection statistics
-  **Multi-language Support**: Add internationalization
-  **Mobile App**: Develop native mobile applications
-  **Database Optimization**: Improve query performance
-  **Testing**: Add comprehensive unit and integration tests
-  **Documentation**: Improve code comments and guides
-  **More Species**: Add training data for additional endangered species
-  **Audio Processing**: Implement noise reduction and audio enhancement
-  **Image Processing**: Add image augmentation and preprocessing

### Code Style Guidelines

- Follow **PEP 8** for Python code
- Use **meaningful variable names**
- Add **docstrings** to functions and classes
- Include **comments** for complex logic
- Write **tests** for new features
- Update **documentation** for API changes

### Adding Training Data

To improve model accuracy, contribute training data:

1. **Audio samples**: Add to `datasets/audio/training/[SpeciesName]/`
2. **Image samples**: Add to `datasets/images/training/[SpeciesName]/`
3. **Naming convention**: Use descriptive filenames
4. **Quality**: Ensure high-quality, properly labeled samples
5. **Copyright**: Only use royalty-free or properly licensed media

---

## 📄 License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2025 Navin Gohite

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

##  Acknowledgements

This project wouldn't be possible without:

- ** Conservationists worldwide** working tirelessly to protect endangered species
- ** Wildlife photographers** who capture these magnificent creatures
- ** Sound recordists** who document animal vocalizations
- ** Machine Learning community** for developing accessible ML tools and libraries
- ** WWF, IUCN** and other organizations for species data and conservation efforts
- ** Open Source contributors** of Flask, scikit-learn, librosa, and other libraries
- ** Researchers** studying and documenting endangered species behaviors

### Special Thanks

- **Python Software Foundation** for Python
- **Flask Team** for the web framework
- **Scikit-learn developers** for ML tools
- **Librosa developers** for audio processing
- **PostgreSQL Community** for the database
- **Bootstrap Team** for UI framework

### Data Sources

- Species information: IUCN Red List, WWF, and various conservation organizations
- Audio samples: Publicly available wildlife sound databases
- Image samples: Creative Commons and public domain sources

---

##  Contact & Support

- **GitHub Issues**: [Report bugs or request features](https://github.com/navingohite/ConservationAI-Endangered-Species-Detection/issues)
- **Email**: navingohite@example.com
- **Project Link**: https://github.com/navingohite/ConservationAI-Endangered-Species-Detection

---

##  Star History

If you find this project helpful, please consider giving it a ⭐ on GitHub!

---

<div align="center">

**Made with ❤️ for Wildlife Conservation**

🐾 Together we can make a difference in protecting endangered species 🐾

</div>