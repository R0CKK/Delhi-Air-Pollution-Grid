import React, { useEffect, useRef } from 'react';
import { MapContainer, TileLayer, GeoJSON } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import L from 'leaflet';
import './MapView.css';

// Fix for Leaflet marker icons
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-shadow.png',
});

const MapView = ({ pollutionData, onCellSelect, selectedPollutant }) => {
  const mapRef = useRef();

  // Delhi coordinates
  const delhiCenter = [28.6139, 77.2090];
  const delhiBounds = [
    [28.40, 76.84], // Southwest
    [28.89, 77.34]  // Northeast
  ];

  // Function to get color based on pollution level
  const getColor = (value) => {
    if (value === undefined || value === null) return '#808080'; // Gray for no data
    
    // AQI-based color scheme
    if (value <= 30) return '#009600';     // Green - Good
    if (value <= 60) return '#64C800';    // Yellow Green - Satisfactory
    if (value <= 90) return '#FFFF00';    // Yellow - Moderate
    if (value <= 120) return '#FF7800';   // Orange - Poor
    if (value <= 250) return '#FF0000';   // Red - Very Poor
    return '#800080';                     // Purple - Severe
  };

  // Create GeoJSON for Delhi grid
  const createGridGeoJSON = () => {
    if (!pollutionData || pollutionData.length === 0) {
      return {
        type: 'FeatureCollection',
        features: []
      };
    }

    const features = pollutionData.map((data, index) => {
      // Create a polygon for each grid cell
      const centerLat = data.latitude;
      const centerLon = data.longitude;
      // Approximate 1km square around center point
      const delta = 0.005; // Approximate degrees for 1km at Delhi's latitude
      
      const polygon = [
        [centerLat - delta, centerLon - delta], // SW
        [centerLat - delta, centerLon + delta], // SE
        [centerLat + delta, centerLon + delta], // NE
        [centerLat + delta, centerLon - delta], // NW
        [centerLat - delta, centerLon - delta]  // Close the polygon
      ];

      return {
        type: 'Feature',
        properties: {
          id: data.grid_cell_id,
          value: data[selectedPollutant],
          timestamp: data.timestamp,
          ...data
        },
        geometry: {
          type: 'Polygon',
          coordinates: [polygon]
        }
      };
    });

    return {
      type: 'FeatureCollection',
      features: features
    };
  };

  // Style function for grid cells
  const style = (feature) => {
    const value = feature.properties.value;
    return {
      fillColor: getColor(value),
      weight: 1,
      opacity: 1,
      color: 'white',
      fillOpacity: 0.7
    };
  };

  // Event handlers for grid cells
  const onEachFeature = (feature, layer) => {
    layer.on({
      click: (e) => {
        if (onCellSelect) {
          onCellSelect(feature.properties.id);
        }
      },
      mouseover: (e) => {
        const layer = e.target;
        layer.setStyle({
          weight: 3,
          color: '#666',
          fillOpacity: 0.9
        });
        
        // Create popup with pollution information
        const prop = feature.properties;
        const popupContent = `
          <div class="popup-content">
            <h4>Grid Cell: ${prop.id}</h4>
            <p>${selectedPollutant.toUpperCase()}: ${prop.value !== undefined ? prop.value.toFixed(2) : 'N/A'}</p>
            <p>Location: ${prop.latitude.toFixed(4)}, ${prop.longitude.toFixed(4)}</p>
            <p>Updated: ${new Date(prop.timestamp).toLocaleString()}</p>
          </div>
        `;
        layer.bindPopup(popupContent).openPopup();
      },
      mouseout: (e) => {
        if (mapRef.current) {
          mapRef.current.resetView();
        }
        e.target.setStyle({
          weight: 1,
          color: 'white',
          fillOpacity: 0.7
        });
      }
    });
  };

  return (
    <div className="map-container">
      <MapContainer 
        center={delhiCenter} 
        zoom={11} 
        minZoom={10} 
        maxZoom={16} 
        bounds={delhiBounds}
        whenCreated={(map) => (mapRef.current = map)}
        style={{ height: '100%', width: '100%' }}
      >
        <TileLayer
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        />
        <GeoJSON
          data={createGridGeoJSON()}
          style={style}
          onEachFeature={onEachFeature}
        />
      </MapContainer>
      
      <div className="pollutant-legend">
        <div className="legend-item">
          <div className="legend-color" style={{ backgroundColor: '#009600' }}></div>
          <span>Good (≤30)</span>
        </div>
        <div className="legend-item">
          <div className="legend-color" style={{ backgroundColor: '#64C800' }}></div>
          <span>Satisfactory (≤60)</span>
        </div>
        <div className="legend-item">
          <div className="legend-color" style={{ backgroundColor: '#FFFF00' }}></div>
          <span>Moderate (≤90)</span>
        </div>
        <div className="legend-item">
          <div className="legend-color" style={{ backgroundColor: '#FF7800' }}></div>
          <span>Poor (≤120)</span>
        </div>
        <div className="legend-item">
          <div className="legend-color" style={{ backgroundColor: '#FF0000' }}></div>
          <span>Very Poor (≤250)</span>
        </div>
        <div className="legend-item">
          <div className="legend-color" style={{ backgroundColor: '#800080' }}></div>
          <span>Severe (>250)</span>
        </div>
      </div>
    </div>
  );
};

export default MapView;