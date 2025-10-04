# Project Setup Guide

## Development Environment

This guide walks you through setting up the development environment for the Delhi Air Pollution Grid project.

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git for version control

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Delhi-Air-Pollution-Grid
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the root directory with the following content:
   ```env
   CPCB_API_KEY=your_cpcb_api_key
   OPENAQ_API_KEY=your_openaq_api_key
   GOOGLE_EARTH_ENGINE_TOKEN=your_earth_engine_token
   API_HOST=0.0.0.0
   API_PORT=8000
   ```

5. **Run the API server**
   ```bash
   cd api
   uvicorn main:app --reload
   ```

## Project Structure

```
Delhi-Air-Pollution-Grid/
├── data/               # Raw and processed data
├── models/             # Trained ML models and checkpoints
├── notebooks/          # Jupyter notebooks for data exploration and model development
├── api/                # Backend API code using FastAPI
├── docs/               # Documentation
├── config.py           # Configuration settings
├── requirements.txt    # Python dependencies
├── README.md           # Project overview
├── .gitignore         # Git ignore patterns
└── __init__.py        # Package initialization
```

## Data Pipeline Overview

1. **Data Collection**: Air quality data from CPCB, OpenAQ, and Sentinel-5P
2. **Preprocessing**: Cleaning, normalization, and grid mapping
3. **Model Training**: Spatial-temporal ML model development
4. **Prediction**: Pollution forecasting across Delhi grid
5. **Visualization**: Dashboard and API for data access

## Next Steps

1. Explore the data ingestion notebook in `notebooks/data_ingestion_tutorial.ipynb`
2. Review and update the API endpoints in `api/main.py`
3. Begin implementing the data collection functions
4. Develop the ML model in the `models/` directory