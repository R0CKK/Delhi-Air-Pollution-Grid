import React from 'react';
import './Header.css';

const Header = () => {
  return (
    <header className="header">
      <div className="header-content">
        <h1>Delhi Air Pollution Dashboard</h1>
        <div className="header-controls">
          <div className="status-indicator">
            <span className="status-dot online"></span>
            <span>Live Data</span>
          </div>
          <div className="last-updated">
            Updated: {new Date().toLocaleTimeString()}
          </div>
        </div>
      </div>
    </header>
  );
};

export default Header;