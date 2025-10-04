import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Header from './Header';
import MapView from './MapView';
import PollutionChart from './PollutionChart';
import PollutionStats from './PollutionStats';
import GridCellSelector from './GridCellSelector';
import './Dashboard.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const Dashboard = () => {
  const [pollutionData, setPollutionData] = useState([]);
  const [predictions, setPredictions] = useState([]);
  const [gridCells, setGridCells] = useState([]);
  const [selectedCell, setSelectedCell] = useState(null);
  const [selectedPollutant, setSelectedPollutant] = useState('pm25');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Fetch current pollution data
  useEffect(() => {
    const fetchData = async () => {
      try {
        setLoading(true);
        const response = await axios.get(`${API_BASE_URL}/api/v1/pollution/current?limit=1000`);
        setPollutionData(response.data);
        
        // Get grid cells as well for reference
        const gridResponse = await axios.get(`${API_BASE_URL}/api/v1/grid`);
        setGridCells(gridResponse.data);
      } catch (err) {
        setError('Failed to fetch pollution data');
        console.error('Error fetching pollution data:', err);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
    
    // Set up polling to refresh data every 5 minutes
    const interval = setInterval(fetchData, 300000);
    return () => clearInterval(interval);
  }, []);

  // Fetch predictions for selected cell
  useEffect(() => {
    if (selectedCell) {
      const fetchPredictions = async () => {
        try {
          const response = await axios.get(`${API_BASE_URL}/api/v1/pollution/forecast/${selectedCell}?hours=24`);
          setPredictions(response.data.forecast_pm25);
        } catch (err) {
          console.error('Error fetching predictions:', err);
        }
      };

      fetchPredictions();
    }
  }, [selectedCell]);

  const handleCellSelect = (cellId) => {
    setSelectedCell(cellId);
  };

  if (loading) {
    return <div className="loading">Loading pollution data...</div>;
  }

  if (error) {
    return <div className="error">Error: {error}</div>;
  }

  return (
    <div className="dashboard">
      <Header />
      
      <div className="dashboard-content">
        <div className="main-content">
          <MapView 
            pollutionData={pollutionData} 
            onCellSelect={handleCellSelect}
            selectedPollutant={selectedPollutant}
          />
          
          <PollutionStats pollutionData={pollutionData} />
        </div>
        
        <div className="side-panel">
          <GridCellSelector
            gridCells={gridCells}
            selectedCell={selectedCell}
            onCellSelect={handleCellSelect}
          />
          
          <div className="control-panel">
            <h3>Controls</h3>
            <div className="control-group">
              <label>Pollutant to display:</label>
              <select 
                value={selectedPollutant} 
                onChange={(e) => setSelectedPollutant(e.target.value)}
              >
                <option value="pm25">PM2.5</option>
                <option value="pm10">PM10</option>
                <option value="no2">NO2</option>
                <option value="so2">SO2</option>
                <option value="co">CO</option>
                <option value="o3">O3</option>
              </select>
            </div>
          </div>
          
          {selectedCell && (
            <div className="cell-details">
              <h3>Analysis for {selectedCell}</h3>
              <PollutionChart 
                cellId={selectedCell} 
                selectedPollutant={selectedPollutant}
                predictions={predictions}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default Dashboard;