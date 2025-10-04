import React, { useState, useEffect } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar
} from 'recharts';
import axios from 'axios';
import './PollutionChart.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const PollutionChart = ({ cellId, selectedPollutant, predictions }) => {
  const [historicalData, setHistoricalData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Fetch historical data for the selected cell
  useEffect(() => {
    const fetchHistoricalData = async () => {
      try {
        setLoading(true);
        setError(null);
        
        const response = await axios.get(`${API_BASE_URL}/api/v1/pollution/${cellId}?limit=48`);
        // Format the data for the chart
        const formattedData = response.data.map(item => ({
          ...item,
          timestamp: new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          date: new Date(item.timestamp).toLocaleDateString()
        })).reverse(); // Reverse to show oldest first
        
        setHistoricalData(formattedData);
      } catch (err) {
        setError('Failed to fetch historical data');
        console.error('Error fetching historical data:', err);
      } finally {
        setLoading(false);
      }
    };

    if (cellId) {
      fetchHistoricalData();
    }
  }, [cellId]);

  if (loading) {
    return <div className="chart-placeholder">Loading chart data...</div>;
  }

  if (error) {
    return <div className="chart-placeholder">Error loading data</div>;
  }

  // Prepare data for chart - combine historical and predictions
  const chartData = [];
  
  // Add historical data with type indicator
  historicalData.forEach(item => {
    chartData.push({
      ...item,
      type: 'historical',
      [selectedPollutant]: item[selectedPollutant]
    });
  });
  
  // Add prediction data if available
  if (predictions && predictions.length > 0) {
    predictions.forEach(pred => {
      const predTime = new Date(pred.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      chartData.push({
        timestamp: predTime,
        [selectedPollutant]: pred.predicted_pm25, // Use appropriate field based on selected pollutant
        type: 'prediction',
        confidence: pred.confidence
      });
    });
  }

  // Get appropriate unit for selected pollutant
  const units = {
    'pm25': 'μg/m³',
    'pm10': 'μg/m³',
    'no2': 'μg/m³',
    'so2': 'μg/m³',
    'co': 'mg/m³',
    'o3': 'μg/m³'
  };

  return (
    <div className="pollution-chart">
      <h4>{selectedPollutant.toUpperCase()} Levels Over Time</h4>
      
      <div className="chart-container">
        <ResponsiveContainer width="100%" height={300}>
          <LineChart
            data={chartData}
            margin={{ top: 5, right: 30, left: 20, bottom: 50 }}
          >
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis 
              dataKey="timestamp" 
              angle={-45} 
              textAnchor="end" 
              height={60}
              tick={{ fontSize: 12 }}
            />
            <YAxis 
              label={{ 
                value: `${selectedPollutant.toUpperCase()} (${units[selectedPollutant]})`, 
                angle: -90, 
                position: 'insideLeft',
                style: { textAnchor: 'middle' }
              }} 
            />
            <Tooltip 
              formatter={(value, name) => [
                name === 'type' ? (value === 'prediction' ? 'Prediction' : 'Historical') : value,
                name === 'type' ? 'Type' : name
              ]}
              labelFormatter={(label) => `Time: ${label}`}
            />
            <Legend />
            <Line
              type="monotone"
              dataKey={selectedPollutant}
              name={selectedPollutant.toUpperCase()}
              stroke="#8884d8"
              activeDot={{ r: 8 }}
              strokeWidth={2}
            />
            <Line
              type="monotone"
              dataKey={selectedPollutant}
              name="Predicted"
              stroke="#ff7300"
              strokeDasharray="5 5"
              strokeWidth={2}
              dot={false}
              connectNulls={false}
              data={predictions && predictions.length > 0 ? chartData.filter(d => d.type === 'prediction') : []}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Additional Statistics */}
      <div className="chart-stats">
        <div className="stat">
          <h5>Current Level</h5>
          <p>{historicalData.length > 0 ? historicalData[historicalData.length - 1][selectedPollutant]?.toFixed(2) || 'N/A' : 'N/A'}</p>
        </div>
        <div className="stat">
          <h5>Daily Average</h5>
          <p>{historicalData.length > 0 ? 
            (historicalData.reduce((sum, item) => sum + (item[selectedPollutant] || 0), 0) / historicalData.length).toFixed(2) : 'N/A'}</p>
        </div>
        <div className="stat">
          <h5>Max Level</h5>
          <p>{historicalData.length > 0 ? 
            Math.max(...historicalData.map(item => item[selectedPollutant] || 0)).toFixed(2) : 'N/A'}</p>
        </div>
      </div>
    </div>
  );
};

export default PollutionChart;