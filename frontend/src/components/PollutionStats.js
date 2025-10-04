import React from 'react';
import './PollutionStats.css';

const PollutionStats = ({ pollutionData }) => {
  if (!pollutionData || pollutionData.length === 0) {
    return <div className="stats-container">No data available</div>;
  }

  // Calculate statistics
  const calculateStats = (pollutant) => {
    const values = pollutionData
      .map(item => item[pollutant])
      .filter(value => value !== undefined && value !== null && !isNaN(value));
    
    if (values.length === 0) return { min: 'N/A', max: 'N/A', avg: 'N/A' };
    
    return {
      min: Math.min(...values).toFixed(2),
      max: Math.max(...values).toFixed(2),
      avg: (values.reduce((sum, val) => sum + val, 0) / values.length).toFixed(2)
    };
  };

  const pm25Stats = calculateStats('pm25');
  const pm10Stats = calculateStats('pm10');
  const no2Stats = calculateStats('no2');
  const so2Stats = calculateStats('so2');

  // Count high pollution alerts
  const highPollutionCount = pollutionData.filter(item => 
    (item.pm25 && item.pm25 > 100) || 
    (item.pm10 && item.pm10 > 150)
  ).length;

  return (
    <div className="stats-container">
      <h3>Delhi Pollution Summary</h3>
      
      <div className="stats-grid">
        <div className="stat-card">
          <h4>PM2.5</h4>
          <div className="stat-values">
            <div className="stat-item">
              <span className="label">Min</span>
              <span className="value">{pm25Stats.min}</span>
            </div>
            <div className="stat-item">
              <span className="label">Max</span>
              <span className="value">{pm25Stats.max}</span>
            </div>
            <div className="stat-item">
              <span className="label">Avg</span>
              <span className="value">{pm25Stats.avg}</span>
            </div>
          </div>
        </div>
        
        <div className="stat-card">
          <h4>PM10</h4>
          <div className="stat-values">
            <div className="stat-item">
              <span className="label">Min</span>
              <span className="value">{pm10Stats.min}</span>
            </div>
            <div className="stat-item">
              <span className="label">Max</span>
              <span className="value">{pm10Stats.max}</span>
            </div>
            <div className="stat-item">
              <span className="label">Avg</span>
              <span className="value">{pm10Stats.avg}</span>
            </div>
          </div>
        </div>
        
        <div className="stat-card">
          <h4>NO2</h4>
          <div className="stat-values">
            <div className="stat-item">
              <span className="label">Min</span>
              <span className="value">{no2Stats.min}</span>
            </div>
            <div className="stat-item">
              <span className="label">Max</span>
              <span className="value">{no2Stats.max}</span>
            </div>
            <div className="stat-item">
              <span className="label">Avg</span>
              <span className="value">{no2Stats.avg}</span>
            </div>
          </div>
        </div>
        
        <div className="stat-card">
          <h4>SO2</h4>
          <div className="stat-values">
            <div className="stat-item">
              <span className="label">Min</span>
              <span className="value">{so2Stats.min}</span>
            </div>
            <div className="stat-item">
              <span className="label">Max</span>
              <span className="value">{so2Stats.max}</span>
            </div>
            <div className="stat-item">
              <span className="label">Avg</span>
              <span className="value">{so2Stats.avg}</span>
            </div>
          </div>
        </div>
      </div>
      
      <div className="alert-summary">
        <h4>Alert Summary</h4>
        <div className="alert-item">
          <span className="alert-label">High Pollution Areas:</span>
          <span className="alert-value">{highPollutionCount} / {pollutionData.length}</span>
        </div>
        <div className="alert-item">
          <span className="alert-label">Last Updated:</span>
          <span className="alert-value">
            {pollutionData.length > 0 ? new Date(pollutionData[0].timestamp).toLocaleString() : 'N/A'}
          </span>
        </div>
      </div>
    </div>
  );
};

export default PollutionStats;