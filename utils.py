import os
import json
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Path to the species information file
SPECIES_INFO_FILE = 'static/data/rare_endangered_species.json'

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

def get_species_info(species_name):
    """Get detailed information about a species"""
    species_data = load_species_data()
    
    # Try to find the species by exact name match
    if species_name in species_data:
        return species_data[species_name]
    
    # Try case-insensitive match
    for name, info in species_data.items():
        if name.lower() == species_name.lower():
            return info
    
    # If not found, return generic information based on the species name
    # This fallback ensures we always return something useful
    return {
        "name": species_name,
        "scientific_name": "Not available",
        "conservation_status": "Endangered",
        "population": "Unknown",
        "habitat": "Various habitats worldwide",
        "threats": [
            "Habitat loss and fragmentation",
            "Poaching and illegal wildlife trade",
            "Climate change",
            "Human-wildlife conflict"
        ],
        "description": f"The {species_name} is an endangered species that requires protection and conservation efforts.",
        "image_url": "",  # No image URL provided as fallback
        "fun_facts": [
            "Every endangered species plays a vital role in its ecosystem",
            "Conservation efforts can help protect these species for future generations"
        ]
    }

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
