"""
FastAPI Backend for Delhi Air Pollution Grid Visualization Dashboard
This module implements REST APIs to serve pollution predictions per grid cell
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import os
import sys
import json
from datetime import datetime, timedelta
from enum import Enum
import random

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import *

# Initialize FastAPI app
app = FastAPI(
    title="Delhi Air Pollution Grid API",
    description="API for accessing air pollution data across Delhi grid cells",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define data models
class Pollutant(str, Enum):
    PM25 = "PM2.5"
    PM10 = "PM10"
    NO2 = "NO2"
    SO2 = "SO2"
    CO = "CO"
    O3 = "O3"

class PollutionReading(BaseModel):
    timestamp: str
    grid_cell_id: str
    latitude: float = Field(..., ge=DELHI_BOUNDARY['min_lat'], le=DELHI_BOUNDARY['max_lat'])
    longitude: float = Field(..., ge=DELHI_BOUNDARY['min_lon'], le=DELHI_BOUNDARY['max_lon'])
    pm25: Optional[float] = Field(None, ge=0)
    pm10: Optional[float] = Field(None, ge=0)
    no2: Optional[float] = Field(None, ge=0)
    so2: Optional[float] = Field(None, ge=0)
    co: Optional[float] = Field(None, ge=0)
    o3: Optional[float] = Field(None, ge=0)
    traffic_density: Optional[float] = Field(None, ge=0)
    temperature: Optional[float] = None
    humidity: Optional[float] = Field(None, ge=0, le=100)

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
    confidence: float = Field(..., ge=0, le=1)

class PollutionForecast(BaseModel):
    grid_cell_id: str
    timestamp: str
    forecast_pm25: List[Dict[str, Any]]  # Contains multiple forecasts with different horizons

class Alert(BaseModel):
    id: str
    grid_cell_id: str
    timestamp: str
    pollutant: Pollutant
    level: str  # "low", "moderate", "high", "very_high", "severe"
    message: str

# Mock data generation functions
def generate_mock_pollution_data(grid_cells: List[Dict], start_time: datetime, end_time: datetime, 
                                num_records_per_cell: int = 24) -> List[Dict]:
    """Generate mock pollution data for the grid cells"""
    data = []
    
    current_time = start_time
    time_step = (end_time - start_time) / num_records_per_cell
    
    for cell in grid_cells:
        for i in range(num_records_per_cell):
            time_offset = current_time + i * time_step
            # Generate correlated pollution values
            base_pm25 = random.uniform(30, 500)
            base_pm10 = base_pm25 * random.uniform(1.1, 1.5)
            no2 = random.uniform(5, 80)
            so2 = random.uniform(2, 30)
            co = random.uniform(0.2, 4.0)
            o3 = random.uniform(10, 150)
            
            reading = {
                "timestamp": time_offset.isoformat(),
                "grid_cell_id": cell['id'],
                "latitude": cell['center_lat'],
                "longitude": cell['center_lon'],
                "pm25": base_pm25,
                "pm10": base_pm10,
                "no2": no2,
                "so2": so2,
                "co": co,
                "o3": o3,
                "traffic_density": random.uniform(0, 100),
                "temperature": random.uniform(10, 45),
                "humidity": random.uniform(20, 90)
            }
            data.append(reading)
    
    return data

def generate_mock_grid_cells() -> List[Dict]:
    """Generate mock Delhi grid cells"""
    grid_cells = []
    cell_size = GRID_CELL_SIZE  # 0.01 degrees ~ 1km
    
    lat_range = np.arange(DELHI_BOUNDARY['min_lat'], DELHI_BOUNDARY['max_lat'], cell_size)
    lon_range = np.arange(DELHI_BOUNDARY['min_lon'], DELHI_BOUNDARY['max_lon'], cell_size)
    
    for i, lat in enumerate(lat_range):
        for j, lon in enumerate(lon_range):
            cell = {
                "id": f"DEL_{i:03d}_{j:03d}",
                "center_lat": lat + cell_size/2,
                "center_lon": lon + cell_size/2,
                "min_lat": lat,
                "max_lat": lat + cell_size,
                "min_lon": lon,
                "max_lon": lon + cell_size
            }
            grid_cells.append(cell)
    
    return grid_cells

# Generate mock data for demonstration
MOCK_GRID_CELLS = generate_mock_grid_cells()[:100]  # Limit for performance in demo
MOCK_POLLUTION_DATA = generate_mock_pollution_data(
    MOCK_GRID_CELLS, 
    datetime.now() - timedelta(days=1), 
    datetime.now(),
    num_records_per_cell=24
)

# API Endpoints

@app.get("/")
def read_root():
    return {
        "message": "Delhi Air Pollution Grid API",
        "version": "1.0.0",
        "endpoints": [
            "/api/v1/pollution/current",
            "/api/v1/pollution/{grid_cell_id}",
            "/api/v1/pollution/predictions",
            "/api/v1/pollution/forecast/{grid_cell_id}",
            "/api/v1/grid",
            "/api/v1/alerts",
            "/api/v1/heatmap"
        ]
    }

@app.get("/api/v1/pollution/current", response_model=List[PollutionReading])
def get_current_pollution(
    limit: int = Query(1000, description="Maximum number of records to return"),
    pollutants: str = Query(None, description="Comma-separated list of pollutants to filter")
):
    """
    Get current pollution readings across all grid cells
    """
    # Filter to latest reading for each grid cell
    df = pd.DataFrame(MOCK_POLLUTION_DATA)
    current_data = df.sort_values('timestamp').groupby('grid_cell_id').last().reset_index()
    
    # Convert to list of dictionaries
    result = current_data.to_dict('records')
    
    # Filter by pollutants if specified
    if pollutants:
        pollutant_list = [p.strip().upper() for p in pollutants.split(',')]
        filtered_result = []
        for record in result:
            filtered_record = {"timestamp": record["timestamp"], "grid_cell_id": record["grid_cell_id"],
                             "latitude": record["latitude"], "longitude": record["longitude"]}
            for p in pollutant_list:
                if p.lower() in record:
                    filtered_record[p.lower()] = record[p.lower()]
            filtered_result.append(PollutionReading(**filtered_record))
        result = filtered_result
    else:
        result = [PollutionReading(**record) for record in result]
    
    # Limit results
    result = result[:limit]
    
    return result

@app.get("/api/v1/pollution/{grid_cell_id}", response_model=List[PollutionReading])
def get_pollution_by_grid_cell(
    grid_cell_id: str,
    start_time: Optional[str] = Query(None, description="Start time in ISO format (YYYY-MM-DDTHH:MM:SS)"),
    end_time: Optional[str] = Query(None, description="End time in ISO format (YYYY-MM-DDTHH:MM:SS)"),
    pollutants: str = Query(None, description="Comma-separated list of pollutants to filter"),
    limit: int = Query(100, description="Maximum number of records to return")
):
    """
    Get pollution history for a specific grid cell
    """
    # Filter data for the requested grid cell
    df = pd.DataFrame(MOCK_POLLUTION_DATA)
    cell_data = df[df['grid_cell_id'] == grid_cell_id]
    
    # Apply time filtering
    if start_time:
        start_dt = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
        cell_data = cell_data[pd.to_datetime(cell_data['timestamp']) >= start_dt]
    
    if end_time:
        end_dt = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
        cell_data = cell_data[pd.to_datetime(cell_data['timestamp']) <= end_dt]
    
    # Sort by timestamp (newest first)
    cell_data = cell_data.sort_values('timestamp', ascending=False)
    
    # Convert to list of dictionaries
    result = cell_data.to_dict('records')
    
    # Apply pollutants filter
    if pollutants:
        pollutant_list = [p.strip().upper() for p in pollutants.split(',')]
        filtered_result = []
        for record in result:
            filtered_record = {"timestamp": record["timestamp"], "grid_cell_id": record["grid_cell_id"],
                             "latitude": record["latitude"], "longitude": record["longitude"]}
            for p in pollutant_list:
                if p.lower() in record:
                    filtered_record[p.lower()] = record[p.lower()]
            filtered_result.append(PollutionReading(**filtered_record))
        result = filtered_result
    else:
        result = [PollutionReading(**record) for record in result]
    
    # Apply limit
    result = result[:limit]
    
    if not result:
        raise HTTPException(status_code=404, detail="No data found for the specified grid cell and time range")
    
    return result

@app.get("/api/v1/pollution/latest_by_pollutant", response_model=Dict[str, List[PollutionReading]])
def get_latest_by_pollutant(pollutant: Pollutant):
    """
    Get the latest readings for a specific pollutant across all grid cells
    """
    df = pd.DataFrame(MOCK_POLLUTION_DATA)
    # Get the latest timestamp
    latest_timestamp = df['timestamp'].max()
    latest_data = df[df['timestamp'] == latest_timestamp]
    
    # Filter by pollutant
    pollutant_data = []
    for _, row in latest_data.iterrows():
        if row[pollutant.lower()] is not None:
            record = {
                "timestamp": row["timestamp"],
                "grid_cell_id": row["grid_cell_id"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                pollutant.lower(): row[pollutant.lower()]
            }
            pollutant_data.append(PollutionReading(**record))
    
    return {pollutant.value: pollutant_data}

@app.get("/api/v1/pollution/predictions", response_model=List[PollutionPrediction])
def get_pollution_predictions(
    grid_cell_id: Optional[str] = Query(None, description="Filter by specific grid cell"),
    limit: int = Query(1000, description="Maximum number of predictions to return")
):
    """
    Get pollution predictions for all or specific grid cells
    """
    # Generate mock predictions (in a real system, this would call the trained model)
    predictions = []
    
    cells_to_process = MOCK_GRID_CELLS if not grid_cell_id else [cell for cell in MOCK_GRID_CELLS if cell['id'] == grid_cell_id]
    
    for cell in cells_to_process[:limit//24]:  # Limit cells to avoid too many predictions
        for i in range(24):  # Next 24 hours
            future_time = datetime.now() + timedelta(hours=i)
            prediction = {
                "grid_cell_id": cell['id'],
                "timestamp": future_time.isoformat(),
                "predicted_pm25": max(10, random.gauss(150, 50)),  # Mock prediction with realistic distribution
                "predicted_pm10": max(20, random.gauss(200, 70)),
                "confidence": random.uniform(0.7, 0.95)
            }
            predictions.append(prediction)
    
    return [PollutionPrediction(**pred) for pred in predictions[:limit]]

@app.get("/api/v1/pollution/forecast/{grid_cell_id}", response_model=PollutionForecast)
def get_pollution_forecast(
    grid_cell_id: str,
    hours: int = Query(24, description="Number of hours to forecast (max 72)")
):
    """
    Get detailed pollution forecast for a specific grid cell
    """
    if hours > 72:
        hours = 72  # Cap at 3 days
    
    if grid_cell_id not in [cell['id'] for cell in MOCK_GRID_CELLS]:
        raise HTTPException(status_code=404, detail="Grid cell not found")
    
    forecast_data = []
    for i in range(hours):
        future_time = datetime.now() + timedelta(hours=i)
        forecast_point = {
            "timestamp": future_time.isoformat(),
            "predicted_pm25": max(10, random.gauss(150, 50)),
            "predicted_pm10": max(20, random.gauss(200, 70)),
            "predicted_no2": max(5, random.gauss(30, 15)),
            "confidence": random.uniform(0.7, 0.95)
        }
        forecast_data.append(forecast_point)
    
    forecast = {
        "grid_cell_id": grid_cell_id,
        "timestamp": datetime.now().isoformat(),
        "forecast_pm25": forecast_data
    }
    
    return PollutionForecast(**forecast)

@app.get("/api/v1/grid", response_model=List[GridCell])
def get_delhi_grid(
    min_lat: Optional[float] = Query(None, ge=DELHI_BOUNDARY['min_lat'], le=DELHI_BOUNDARY['max_lat']),
    max_lat: Optional[float] = Query(None, ge=DELHI_BOUNDARY['min_lat'], le=DELHI_BOUNDARY['max_lat']),
    min_lon: Optional[float] = Query(None, ge=DELHI_BOUNDARY['min_lon'], le=DELHI_BOUNDARY['max_lon']),
    max_lon: Optional[float] = Query(None, ge=DELHI_BOUNDARY['min_lon'], le=DELHI_BOUNDARY['max_lon'])
):
    """
    Get the grid definition for Delhi with optional bounding box filtering
    """
    filtered_grid = MOCK_GRID_CELLS
    
    # Apply bounding box filter
    if min_lat is not None:
        filtered_grid = [cell for cell in filtered_grid if cell['max_lat'] >= min_lat]
    if max_lat is not None:
        filtered_grid = [cell for cell in filtered_grid if cell['min_lat'] <= max_lat]
    if min_lon is not None:
        filtered_grid = [cell for cell in filtered_grid if cell['max_lon'] >= min_lon]
    if max_lon is not None:
        filtered_grid = [cell for cell in filtered_grid if cell['min_lon'] <= max_lon]
    
    return [GridCell(**cell) for cell in filtered_grid]

@app.get("/api/v1/alerts", response_model=List[Alert])
def get_pollution_alerts(
    grid_cell_id: Optional[str] = Query(None, description="Filter by specific grid cell"),
    pollutant: Optional[Pollutant] = Query(None, description="Filter by specific pollutant"),
    limit: int = Query(50, description="Maximum number of alerts to return")
):
    """
    Get pollution alerts for Delhi grid
    """
    alerts = []
    
    # Generate mock alerts based on pollution levels
    df = pd.DataFrame(MOCK_POLLUTION_DATA)
    latest_data = df.sort_values('timestamp').groupby('grid_cell_id').last()
    
    for idx, row in latest_data.iterrows():
        # Generate alerts for high pollution levels
        for pollutant_type in ['pm25', 'pm10', 'no2', 'so2']:
            value = row[pollutant_type]
            if value is not None:
                level = "low"
                message = ""
                
                if value > 300:
                    level = "severe"
                    message = f"Severe {pollutant_type.upper()} levels detected"
                elif value > 200:
                    level = "very_high"
                    message = f"Very high {pollutant_type.upper()} levels detected"
                elif value > 100:
                    level = "high"
                    message = f"High {pollutant_type.upper()} levels detected"
                elif value > 50:
                    level = "moderate"
                    message = f"Moderate {pollutant_type.upper()} levels detected"
                
                if level != "low":
                    alert = {
                        "id": f"alert_{row['grid_cell_id']}_{pollutant_type}_{datetime.now().timestamp()}",
                        "grid_cell_id": row['grid_cell_id'],
                        "timestamp": row['timestamp'],
                        "pollutant": Pollutant[pollutant_type.upper()] if pollutant_type != 'o3' else Pollutant.O3,
                        "level": level,
                        "message": message
                    }
                    alerts.append(alert)
    
    # Apply filters
    if grid_cell_id:
        alerts = [alert for alert in alerts if alert['grid_cell_id'] == grid_cell_id]
    
    if pollutant:
        alerts = [alert for alert in alerts if alert['pollutant'] == pollutant]
    
    # Sort by timestamp (newest first) and apply limit
    alerts = sorted(alerts, key=lambda x: x['timestamp'], reverse=True)[:limit]
    
    return [Alert(**alert) for alert in alerts]

@app.get("/api/v1/heatmap", response_model=List[Dict[str, Any]])
def get_pollution_heatmap(
    pollutant: Pollutant = Query(Pollutant.PM25, description="Pollutant to create heatmap for"),
    timestamp: Optional[str] = Query(None, description="Specific timestamp for heatmap (default: latest)")
):
    """
    Get pollution heatmap data for visualization
    """
    df = pd.DataFrame(MOCK_POLLUTION_DATA)
    
    if timestamp:
        target_time = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        # Find closest timestamp in data
        df['time_diff'] = abs(pd.to_datetime(df['timestamp']) - target_time)
        heatmap_data = df.loc[df.groupby('grid_cell_id')['time_diff'].idxmin()]
    else:
        # Get latest data for each grid cell
        heatmap_data = df.sort_values('timestamp').groupby('grid_cell_id').last().reset_index()
    
    # Prepare heatmap data
    heatmap = []
    for _, row in heatmap_data.iterrows():
        cell_data = {
            "grid_cell_id": row['grid_cell_id'],
            "latitude": row['latitude'],
            "longitude": row['longitude'],
            "value": row[pollutant.lower()],
            "timestamp": row['timestamp']
        }
        # Include all pollutant values for frontend flexibility
        for p in ['pm25', 'pm10', 'no2', 'so2', 'co', 'o3']:
            if p in row and row[p] is not None:
                cell_data[p] = row[p]
        
        heatmap.append(cell_data)
    
    return heatmap

@app.get("/api/v1/stats")
def get_pollution_statistics():
    """
    Get overall pollution statistics
    """
    df = pd.DataFrame(MOCK_POLLUTION_DATA)
    
    # Get latest data for statistics
    latest_df = df.sort_values('timestamp').groupby('grid_cell_id').last()
    
    stats = {
        "total_grid_cells": len(MOCK_GRID_CELLS),
        "active_monitoring_points": len(latest_df),
        "last_updated": latest_df['timestamp'].max(),
        "pollutant_stats": {
            "pm25": {
                "min": float(latest_df['pm25'].min()) if 'pm25' in latest_df.columns else None,
                "max": float(latest_df['pm25'].max()) if 'pm25' in latest_df.columns else None,
                "avg": float(latest_df['pm25'].mean()) if 'pm25' in latest_df.columns else None,
                "median": float(latest_df['pm25'].median()) if 'pm25' in latest_df.columns else None
            },
            "pm10": {
                "min": float(latest_df['pm10'].min()) if 'pm10' in latest_df.columns else None,
                "max": float(latest_df['pm10'].max()) if 'pm10' in latest_df.columns else None,
                "avg": float(latest_df['pm10'].mean()) if 'pm10' in latest_df.columns else None,
                "median": float(latest_df['pm10'].median()) if 'pm10' in latest_df.columns else None
            }
        }
    }
    
    return stats

@app.get("/api/v1/trends/{grid_cell_id}")
def get_pollution_trends(
    grid_cell_id: str,
    pollutant: Pollutant = Query(Pollutant.PM25),
    hours: int = Query(168, description="Number of hours to look back (max 168 for 1 week)")
):
    """
    Get pollution trends for a specific grid cell
    """
    if hours > 168:
        hours = 168
    
    df = pd.DataFrame(MOCK_POLLUTION_DATA)
    cell_data = df[df['grid_cell_id'] == grid_cell_id]
    
    # Filter by time range
    from_time = datetime.now() - timedelta(hours=hours)
    cell_data = cell_data[pd.to_datetime(cell_data['timestamp']) >= from_time]
    
    # Sort by timestamp
    cell_data = cell_data.sort_values('timestamp')
    
    trends = {
        "grid_cell_id": grid_cell_id,
        "pollutant": pollutant.value,
        "trend_data": []
    }
    
    for _, row in cell_data.iterrows():
        trends["trend_data"].append({
            "timestamp": row['timestamp'],
            "value": row[pollutant.lower()]
        })
    
    return trends

# Health check endpoint
@app.get("/health")
def health_check():
    """
    Health check endpoint
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "api_version": "1.0.0"
    }

# Run the API server if this script is executed directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)