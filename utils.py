import os
import json
import logging
import re
from types import SimpleNamespace

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Path to the species information file
SPECIES_INFO_FILE = 'static/data/rare_endangered_species.json'
ALL_SPECIES_INFO_FILE = 'static/data/endangered_species.json'
IMAGE_TRAINING_DIR = 'datasets/images/training'

COMMON_SPECIES_DETAILS = {
    "Animal": {
        "name": "Animal",
        "scientific_name": "Various species",
        "conservation_status": "Not Evaluated",
        "population": "Unknown",
        "habitat": "Varies by species",
        "threats": ["Habitat loss", "Human-wildlife conflict", "Climate change"],
        "description": "A general animal class used by the image detection model when a more specific species is not available.",
        "image_url": "",
        "fun_facts": ["This class helps the model separate wildlife from specific conservation target species."]
    },
    "Cat": {
        "name": "Cat",
        "scientific_name": "Felis catus",
        "conservation_status": "Least Concern",
        "population": "Common domesticated species",
        "habitat": "Human settlements worldwide",
        "threats": ["Traffic", "Disease", "Habitat hazards"],
        "description": "Domestic cats are included as a comparison class for the image detection model.",
        "image_url": "",
        "fun_facts": ["Domestic cats are often included in animal classifiers to reduce confusion with wild cats."]
    },
    "Domestic Cat": {
        "name": "Domestic Cat",
        "scientific_name": "Felis catus",
        "conservation_status": "Least Concern",
        "population": "Common domesticated species",
        "habitat": "Human settlements worldwide",
        "threats": ["Traffic", "Disease", "Habitat hazards"],
        "description": "Domestic cats are included as a comparison class for the image detection model.",
        "image_url": "",
        "fun_facts": ["Domestic cats are often included in animal classifiers to reduce confusion with wild cats."]
    },
    "Dog": {
        "name": "Dog",
        "scientific_name": "Canis lupus familiaris",
        "conservation_status": "Least Concern",
        "population": "Common domesticated species",
        "habitat": "Human settlements worldwide",
        "threats": ["Traffic", "Disease", "Habitat hazards"],
        "description": "Dogs are included as a comparison class for the image detection model.",
        "image_url": "",
        "fun_facts": ["Dog images help the model distinguish common domestic animals from endangered wildlife."]
    },
    "Human": {
        "name": "Human",
        "scientific_name": "Homo sapiens",
        "conservation_status": "Not Evaluated",
        "population": "Global population",
        "habitat": "Worldwide",
        "threats": [],
        "description": "Humans are included as a model class so live camera frames containing people can be classified separately from wildlife.",
        "image_url": "",
        "fun_facts": ["Human examples are useful for live camera testing because people often appear in camera frames."]
    }
}

COMPACT_NAME_MAP = {
    "AmurLeopard": "Amur Leopard",
    "DomesticCat": "Domestic Cat",
    "GrayWolf": "Gray Wolf",
    "JavanRhino": "Javan Rhino",
    "NorthernWhiteRhino": "Northern White Rhino",
    "SumatranOrangutan": "Sumatran Orangutan",
    "MalayanTiger": "Malayan Tiger",
    "AsianElephant": "Asian Elephant",
    "SumatranElephant": "Sumatran Elephant",
    "MountainGorilla": "Mountain Gorilla",
    "CrossRiverGorilla": "Cross River Gorilla",
    "EasternLowlandGorilla": "Eastern Lowland Gorilla",
    "BlueWhale": "Blue Whale",
    "NorthernRightWhale": "Northern Right Whale",
    "BlackRhino": "Black Rhino",
    "SumatranRhino": "Sumatran Rhino",
    "GiantPanda": "Giant Panda",
    "HawksbillTurtle": "Hawksbill Turtle",
    "BorneanOrangutan": "Bornean Orangutan"
}
ENDANGERED_STATUSES = {
    "Critically Endangered",
    "Endangered",
    "Vulnerable",
}

def load_species_data():
    """Load species information from the JSON file"""
    try:
        if os.path.exists(SPECIES_INFO_FILE):
            with open(SPECIES_INFO_FILE, 'r') as f:
                return json.load(f)
        else:
            logger.warning(f"Species info file not found: {SPECIES_INFO_FILE}")
            return {}
    except Exception as e:
        logger.error(f"Error loading species data: {str(e)}")
        return {}

def load_all_species_data():
    """Load and merge all curated species information files."""
    species_data = {}
    for path in [ALL_SPECIES_INFO_FILE, SPECIES_INFO_FILE]:
        try:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    species_data.update(json.load(f))
            else:
                logger.warning(f"Species info file not found: {path}")
        except Exception as e:
            logger.error(f"Error loading species data from {path}: {str(e)}")

    species_data.update(COMMON_SPECIES_DETAILS)
    return species_data

def display_species_name(name):
    """Convert model/dataset folder names into readable display names."""
    if name in COMPACT_NAME_MAP:
        return COMPACT_NAME_MAP[name]
    return re.sub(r'(?<!^)(?=[A-Z])', ' ', name).replace('_', ' ').strip()

def normalize_species_name(name):
    """Normalize model labels, folder names, and JSON names to one display form."""
    if not name:
        return None
    cleaned = str(name).replace('-', ' ').replace('_', ' ').strip()
    compact_key = cleaned.replace(' ', '')
    if compact_key in COMPACT_NAME_MAP:
        return COMPACT_NAME_MAP[compact_key]
    return display_species_name(compact_key)

def is_endangered_status(status):
    """Return True for species statuses that should trigger conservation emphasis."""
    return status in ENDANGERED_STATUSES

def get_training_species_names():
    """Return species/class names available in the image training dataset."""
    if not os.path.isdir(IMAGE_TRAINING_DIR):
        return []
    return sorted(
        display_species_name(name)
        for name in os.listdir(IMAGE_TRAINING_DIR)
        if os.path.isdir(os.path.join(IMAGE_TRAINING_DIR, name))
    )

def get_species_catalog():
    """Build the Species Database catalog from JSON data and training folders."""
    species_data = load_all_species_data()
    catalog = {}

    for key, details in species_data.items():
        display_name = details.get("name", key)
        catalog[display_name.lower()] = SimpleNamespace(
            name=display_name,
            conservation_status=details.get("conservation_status", "Unknown"),
            scientific_name=details.get("scientific_name", "Unknown")
        )

    for display_name in get_training_species_names():
        details = get_species_info(display_name)
        catalog[display_name.lower()] = SimpleNamespace(
            name=details.get("name", display_name),
            conservation_status=details.get("conservation_status", "Unknown"),
            scientific_name=details.get("scientific_name", "Unknown")
        )

    return sorted(catalog.values(), key=lambda species: species.name)

def get_species_info(species_name):
    """Get detailed information about a species"""
    species_data = load_all_species_data()
    display_name = normalize_species_name(species_name) or display_species_name(species_name)
    
    # Try to find the species by exact name match
    if species_name in species_data:
        return species_data[species_name]
    if display_name in species_data:
        return species_data[display_name]
    
    # Try case-insensitive match
    for name, info in species_data.items():
        if name.lower() == species_name.lower() or name.lower() == display_name.lower():
            return info

    compact_display = display_species_name(str(species_name).replace(" ", ""))
    for name, info in species_data.items():
        if name.lower() == compact_display.lower():
            return info
    
    # If not found, return generic information based on the species name
    # This fallback ensures we always return something useful
    return {
        "name": display_name,
        "scientific_name": "Not available",
        "conservation_status": "Unknown",
        "population": "Unknown",
        "habitat": "Various habitats worldwide",
        "threats": [
            "Habitat loss and fragmentation",
            "Poaching and illegal wildlife trade",
            "Climate change",
            "Human-wildlife conflict"
        ],
        "description": f"{display_name} is included in the available animal detection dataset. Detailed conservation metadata has not been added yet.",
        "image_url": "",  # No image URL provided as fallback
        "fun_facts": [
            "Every endangered species plays a vital role in its ecosystem",
            "Conservation efforts can help protect these species for future generations"
        ]
    }

def get_live_detectable_endangered_species():
    """Return endangered catalog species the bundled live classifier can name today."""
    supported_model_labels = {
        "AmurLeopard",
        "JavanRhino",
        "NorthernWhiteRhino",
        "SumatranOrangutan",
        "Tiger",
        "Vaquita",
    }
    detectable = []
    for model_label in supported_model_labels:
        info = get_species_info(model_label)
        if is_endangered_status(info.get("conservation_status")):
            detectable.append(info)
    return sorted(detectable, key=lambda item: item["name"])

def format_confidence(confidence):
    """Format confidence score as a percentage"""
    return f"{confidence * 100:.2f}%"

def get_conservation_status_badge_class(status):
    """Return the appropriate Bootstrap badge class based on conservation status"""
    status_map = {
        "Extinct": "danger",
        "Extinct in the Wild": "danger",
        "Critically Endangered": "danger",
        "Endangered": "warning",
        "Vulnerable": "warning",
        "Near Threatened": "info",
        "Least Concern": "success",
        "Data Deficient": "secondary",
        "Not Evaluated": "secondary"
    }
    
    return status_map.get(status, "secondary")
