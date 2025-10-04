import React from 'react';
import './App.css';
import Dashboard from './components/Dashboard';

function App() {
  return (
    <div className="App">
      <header className="App-header">
        <h1>Delhi Air Pollution Dashboard</h1>
        <p>Real-time monitoring and prediction of air pollution across Delhi</p>
      </header>
      <Dashboard />
    </div>
  );
}

export default App;