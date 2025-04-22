import json
import os
import logging
from app import app, db
from models import Species

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Path to our species data file
SPECIES_DATA_FILE = 'static/data/rare_endangered_species.json'

def populate_species_database():
    """
    Populates the species database with information from the JSON file.
    Focuses on the 5 rare endangered species plus common detection subjects.
    """
    logger.info("Starting species database population")
    
    # Load species data from JSON file
    try:
        with open(SPECIES_DATA_FILE, 'r') as f:
            species_data = json.load(f)
            logger.info(f"Loaded {len(species_data)} species from JSON file")
    except Exception as e:
        logger.error(f"Error loading species data: {str(e)}")
        return
    
    # Target rare species we want to focus on
    rare_species = [
        "Vaquita",
        "Amur Leopard",
        "Javan Rhino",
        "Northern White Rhino",
        "Sumatran Orangutan"
    ]
    
    # Also include common detection subjects for comparison
    common_species = [
        "Domestic Cat",
        "Gray Wolf"
    ]
    
    # Combined list of species to add
    target_species = rare_species + common_species
    
    # First, clear existing data
    try:
        Species.query.delete()
        db.session.commit()
        logger.info("Cleared existing species data")
    except Exception as e:
        logger.error(f"Error clearing existing species data: {str(e)}")
        db.session.rollback()
    
    # Add each species to the database
    for species_name in target_species:
        if species_name in species_data:
            species_info = species_data[species_name]
            
            # Create a Species object
            species = Species(
                name=species_info["name"],
                scientific_name=species_info["scientific_name"],
                conservation_status=species_info["conservation_status"],
                description=species_info["description"],
                habitat=species_info["habitat"],
                # Convert the threats list to a string
                threats=", ".join(species_info["threats"])
            )
            
            try:
                db.session.add(species)
                logger.info(f"Added species: {species_name}")
            except Exception as e:
                logger.error(f"Error adding species {species_name}: {str(e)}")
                db.session.rollback()
    
    # Commit all changes
    try:
        db.session.commit()
        logger.info("Species database population completed successfully")
    except Exception as e:
        logger.error(f"Error committing species data: {str(e)}")
        db.session.rollback()

if __name__ == "__main__":
    with app.app_context():
        populate_species_database()