"""
Configuration file for Delhi Air Pollution Grid AI Model
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Data paths
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Model paths
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# API configuration
API_HOST = os.getenv('API_HOST', '0.0.0.0')
API_PORT = int(os.getenv('API_PORT', 8000))

# Delhi coordinates and grid configuration
DELHI_CENTER = (28.6139, 77.2090)  # Latitude, Longitude
DELHI_BOUNDARY = {
    'min_lat': 28.40,
    'max_lat': 28.89,
    'min_lon': 76.84,
    'max_lon': 77.34
}

# Grid configuration (in degrees, approximately 1km cells)
GRID_CELL_SIZE = 0.01  # Approximately 1km at Delhi's latitude

# Pollutants to track
POLLUTANTS = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']

# API Keys and endpoints (to be set in environment variables)
CPCB_API_KEY = os.getenv('CPCB_API_KEY')
OPENAQ_API_KEY = os.getenv('OPENAQ_API_KEY')
GOOGLE_EARTH_ENGINE_TOKEN = os.getenv('GOOGLE_EARTH_ENGINE_TOKEN')