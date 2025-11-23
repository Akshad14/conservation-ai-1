# Training Datasets for Endangered Species Detection

This directory contains the training data for the machine learning models used in the Endangered Species Detection system.

## Directory Structure

The datasets are organized as follows:

```
datasets/
├── images/
│   └── training/
│       ├── Vaquita/                # Images of Vaquita
│       ├── AmurLeopard/            # Images of Amur Leopard
│       ├── JavanRhino/             # Images of Javan Rhino
│       ├── NorthernWhiteRhino/     # Images of Northern White Rhino
│       ├── SumatranOrangutan/      # Images of Sumatran Orangutan
│       ├── DomesticCat/            # Images of Domestic Cat (for comparison)
│       ├── GrayWolf/               # Images of Gray Wolf (for comparison)
│       └── OtherAnimal/            # Images of other animals
└── audio/
    └── training/
        ├── Vaquita/                # Sounds of Vaquita
        ├── AmurLeopard/            # Sounds of Amur Leopard
        ├── JavanRhino/             # Sounds of Javan Rhino
        ├── NorthernWhiteRhino/     # Sounds of Northern White Rhino
        ├── SumatranOrangutan/      # Sounds of Sumatran Orangutan
        ├── DomesticCat/            # Sounds of Domestic Cat (for comparison)
        ├── GrayWolf/               # Sounds of Gray Wolf (for comparison)
        └── OtherAnimal/            # Sounds of other animals
```

## Adding Training Data

### Image Data
1. Place image files (.jpg, .png, .jpeg, etc.) into the appropriate species folder under `datasets/images/training/`.
2. For best results, use high-quality images that clearly show the animal.
3. It's recommended to have at least 10-20 images per species for basic training.

### Audio Data
1. Place audio files (.wav, .mp3, .ogg, .flac, etc.) into the appropriate species folder under `datasets/audio/training/`.
2. For best results, use clear recordings of the animal sounds with minimal background noise.
3. It's recommended to have at least 5-10 audio samples per species for basic training.

## Training the Models

After adding your training data, run the training scripts:

```bash
python ../scripts/train_image_model.py  # To train the image classification model
python ../scripts/train_audio_model.py  # To train the audio classification model
```

The trained models will be saved in the `models/` directory and automatically used by the detection system.

## Notes on Data Collection

- For endangered species, it may be challenging to find many samples. Focus on quality over quantity.
- If possible, include samples from different angles, lighting conditions, and environments.
- For audio, include samples of different vocalizations if available.
- The "OtherAnimal" category can be used for animals that don't fit into the other categories, helping the model learn better boundaries.