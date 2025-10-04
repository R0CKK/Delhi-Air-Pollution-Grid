"""
Main API module for Delhi Air Pollution Grid
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import json
import os

# Import project configuration
from config import *

app = FastAPI(
    title="Delhi Air Pollution Grid API",
    description="API for accessing air pollution data across Delhi grid cells",
    version="0.1.0"
)

# Define data models
class PollutionReading(BaseModel):
    timestamp: str
    grid_cell_id: str
    latitude: float
    longitude: float
    pm25: Optional[float] = None
    pm10: Optional[float] = None
    no2: Optional[float] = None
    so2: Optional[float] = None
    co: Optional[float] = None
    o3: Optional[float] = None

class GridCell(BaseModel):
    id: str
    center_lat: float
    center_lon: float
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float

class PollutionPrediction(BaseModel):
    grid_cell_id: str
    timestamp: str
    predicted_pm25: float
    predicted_pm10: float

# Mock data for demonstration
MOCK_POLLUTION_DATA = [
    {
        "timestamp": "2023-10-01T10:00:00Z",
        "grid_cell_id": "28.6139_77.2090",
        "latitude": 28.6139,
        "longitude": 77.2090,
        "pm25": 150.5,
        "pm10": 280.2,
        "no2": 25.3,
        "so2": 8.7,
        "co": 1.2,
        "o3": 45.6
    }
]

MOCK_GRID_CELLS = [
    {
        "id": "28.6139_77.2090",
        "center_lat": 28.6139,
        "center_lon": 77.2090,
        "min_lat": 28.6039,
        "max_lat": 28.6239,
        "min_lon": 77.1990,
        "max_lon": 77.2190
    }
]

@app.get("/")
def read_root():
    return {"message": "Delhi Air Pollution Grid API", "version": "0.1.0"}

@app.get("/api/v1/pollution/current", response_model=List[PollutionReading])
def get_current_pollution():
    """
    Get current pollution readings across all grid cells
    """
    return MOCK_POLLUTION_DATA

@app.get("/api/v1/pollution/{grid_cell_id}", response_model=List[PollutionReading])
def get_pollution_by_grid_cell(grid_cell_id: str, limit: int = 24):
    """
    Get pollution history for a specific grid cell
    """
    # Filter data for the requested grid cell
    filtered_data = [reading for reading in MOCK_POLLUTION_DATA if reading["grid_cell_id"] == grid_cell_id]
    
    # Limit results if necessary
    if len(filtered_data) > limit:
        filtered_data = filtered_data[:limit]
    
    if not filtered_data:
        raise HTTPException(status_code=404, detail="No data found for the specified grid cell")
    
    return filtered_data

@app.get("/api/v1/grid", response_model=List[GridCell])
def get_delhi_grid():
    """
    Get the grid definition for Delhi
    """
    return MOCK_GRID_CELLS

@app.get("/api/v1/pollution/predictions", response_model=List[PollutionPrediction])
def get_pollution_predictions():
    """
    Get pollution predictions for all grid cells
    """
    # This would call the ML model in a real implementation
    predictions = [
        {
            "grid_cell_id": "28.6139_77.2090",
            "timestamp": "2023-10-02T10:00:00Z",
            "predicted_pm25": 145.2,
            "predicted_pm10": 275.8
        }
    ]
    return predictions

@app.get("/api/v1/pollution/predictions/{grid_cell_id}", response_model=List[PollutionPrediction])
def get_prediction_by_grid_cell(grid_cell_id: str):
    """
    Get pollution predictions for a specific grid cell
    """
    # Filter predictions for the requested grid cell
    predictions = [
        pred for pred in [
            {
                "grid_cell_id": "28.6139_77.2090",
                "timestamp": "2023-10-02T10:00:00Z",
                "predicted_pm25": 145.2,
                "predicted_pm10": 275.8
            }
        ] if pred["grid_cell_id"] == grid_cell_id
    ]
    
    if not predictions:
        raise HTTPException(status_code=404, detail="No predictions found for the specified grid cell")
    
    return predictions

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)