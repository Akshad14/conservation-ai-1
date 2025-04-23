# Endangered Species Conservation Technology Platform

This is a sophisticated conservation technology platform that leverages advanced audio and image analysis to identify and track endangered wildlife species.

## Key Features
- Machine Learning for species detection
- Audio analysis for identifying animal sounds
- Image recognition for animal identification
- Web interface for conservation insights
- Species database with detailed conservation information

## Focused Species
This platform specializes in detecting and tracking five critically endangered species:
1. Vaquita
2. Amur Leopard
3. Javan Rhino
4. Northern White Rhino
5. Sumatran Orangutan

Additionally, it can identify common species like Domestic Cat and Gray Wolf for comparison.

## Project Structure
- `/app.py` - Main Flask application
- `/models.py` - Database models
- `/audio_detector.py` - Audio analysis system
- `/image_detector.py` - Image analysis system
- `/datasets/` - Training data for machine learning models
- `/models/` - Trained machine learning models
- `/train_image_model.py` - Script to train the image detection model
- `/train_audio_model.py` - Script to train the audio detection model
- `/demo_trained_models.py` - Demo script to test trained models

## How It Works
This platform uses machine learning models trained on images and sounds of various animal species. The models extract features from uploaded files and predict which species they belong to.

### Image Detection
The image detector extracts features such as:
- Color distributions
- Texture patterns
- Edge density
- Spotted pattern detection
- Color intensity analysis

### Audio Detection
The audio detector extracts features such as:
- Mel-frequency cepstral coefficients (MFCCs)
- Spectral centroid
- Zero crossing rate
- Spectral rolloff
- Tempo and rhythm

## Getting Started

### Training the Models
1. Add training data to the appropriate directories:
   - `/datasets/images/training/<species_name>/` - For image samples
   - `/datasets/audio/training/<species_name>/` - For audio samples

2. Run the training scripts:
   ```
   python train_image_model.py
   python train_audio_model.py
   ```

3. Update the application to use the trained models:
   ```
   python update_app.py
   ```

### Running the Demo
To test the trained models:
```
python demo_trained_models.py image path/to/image.jpg
python demo_trained_models.py audio path/to/audio.mp3
```

### Running the Web Application
To start the web application:
```
gunicorn --bind 0.0.0.0:5000 --reuse-port --reload main:app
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