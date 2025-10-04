import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './GridCellSelector.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const GridCellSelector = ({ gridCells, selectedCell, onCellSelect }) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [filteredCells, setFilteredCells] = useState([]);
  const [loading, setLoading] = useState(false);

  // Filter grid cells based on search term
  useEffect(() => {
    if (!gridCells || gridCells.length === 0) return;
    
    const filtered = gridCells.filter(cell => 
      cell.id.toLowerCase().includes(searchTerm.toLowerCase()) ||
      `${cell.center_lat.toFixed(4)}, ${cell.center_lon.toFixed(4)}`.includes(searchTerm)
    );
    
    setFilteredCells(filtered.slice(0, 50)); // Limit to first 50 results
  }, [gridCells, searchTerm]);

  const handleSearch = (e) => {
    setSearchTerm(e.target.value);
  };

  const handleQuickSelect = async (cellId) => {
    if (onCellSelect) {
      onCellSelect(cellId);
    }
  };

  // Get some sample cells for quick selection
  const getSampleCells = () => {
    if (!gridCells || gridCells.length < 4) return [];
    
    // Return first 4 cells as examples
    return gridCells.slice(0, 4);
  };

  return (
    <div className="grid-cell-selector">
      <h3>Grid Cell Selection</h3>
      
      <div className="search-section">
        <input
          type="text"
          placeholder="Search grid cells by ID or coordinates..."
          value={searchTerm}
          onChange={handleSearch}
          className="search-input"
        />
      </div>
      
      <div className="quick-select">
        <h4>Quick Select</h4>
        <div className="quick-select-grid">
          {getSampleCells().map((cell, index) => (
            <button
              key={index}
              className={`quick-select-btn ${selectedCell === cell.id ? 'selected' : ''}`}
              onClick={() => handleQuickSelect(cell.id)}
            >
              {cell.id}
            </button>
          ))}
        </div>
      </div>
      
      <div className="cell-list">
        <h4>All Grid Cells</h4>
        {loading ? (
          <div>Loading...</div>
        ) : (
          <ul className="cell-list-ul">
            {filteredCells.map((cell) => (
              <li
                key={cell.id}
                className={`cell-list-item ${selectedCell === cell.id ? 'selected' : ''}`}
                onClick={() => handleQuickSelect(cell.id)}
              >
                <div className="cell-id">{cell.id}</div>
                <div className="cell-coords">
                  ({cell.center_lat.toFixed(4)}, {cell.center_lon.toFixed(4)})
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
};

export default GridCellSelector;