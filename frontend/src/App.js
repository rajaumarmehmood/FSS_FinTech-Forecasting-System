import React, { useState } from 'react';
import BasicDashboard from './components/BasicDashboard';
import PortfolioDashboard from './components/PortfolioDashboard';
import TradingInterface from './components/TradingInterface';
import './App.css';

function App() {
  const [activeView, setActiveView] = useState('portfolio');

  return (
    <div className="App">
      <nav className="app-navbar">
        <div className="nav-brand">
          <h1>🎯 FinTech Forecasting System</h1>
        </div>
        <div className="nav-links">
          <button 
            className={`nav-btn ${activeView === 'portfolio' ? 'active' : ''}`}
            onClick={() => setActiveView('portfolio')}
          >
            💼 Portfolio
          </button>
          <button 
            className={`nav-btn ${activeView === 'trading' ? 'active' : ''}`}
            onClick={() => setActiveView('trading')}
          >
            📈 Trading
          </button>
          <button 
            className={`nav-btn ${activeView === 'basic' ? 'active' : ''}`}
            onClick={() => setActiveView('basic')}
          >
            📊 Analytics
          </button>
        </div>
      </nav>
      
      <div className="app-content">
        {activeView === 'portfolio' && <PortfolioDashboard />}
        {activeView === 'trading' && <TradingInterface />}
        {activeView === 'basic' && <BasicDashboard />}
      </div>
    </div>
  );
}

export default App;
