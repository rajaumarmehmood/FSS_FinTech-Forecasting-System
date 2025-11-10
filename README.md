# 🚀 FinTech Forecasting System - Complete Guide

A comprehensive adaptive learning system for cryptocurrency price forecasting with portfolio management, continuous learning, and an interactive web dashboard.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
- [Running the System](#running-the-system)
- [API Endpoints](#api-endpoints)
- [System Components](#system-components)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

This system implements a complete FinTech forecasting platform with:

- **Dual Model Architecture**: LSTM (Long Short-Term Memory) and Random Forest models
- **Multiple Time Horizons**: 1-hour, 24-hour, and 72-hour predictions
- **Adaptive & Continuous Learning**: Fine-tuning (LSTM) and warm-start (RF) capabilities
- **Portfolio Management**: Simulated trading with performance tracking
- **Interactive Dashboard**: React-based frontend with real-time monitoring
- **RESTful API**: Flask backend serving all data and predictions

---

## ✨ Features

### 1. **Adaptive & Continuous Learning**
- ✅ **Fine-tuning**: LSTM models load existing weights and continue training with lower learning rate
- ✅ **Warm-start**: Random Forest models extend existing trees incrementally
- ✅ **Scheduled Retraining**: Automatic daily retraining (1-day threshold)
- ✅ **Model Versioning**: Timestamped snapshots of all trained models
- ✅ **Performance Tracking**: Continuous logging of metrics (MAE, RMSE, R², Direction Accuracy)

### 2. **Continuous Evaluation & Monitoring**
- ✅ **Automatic Evaluation**: Models evaluated on every run
- ✅ **Metrics Storage**: All metrics saved to CSV files
- ✅ **Interactive Charts**: Candlestick charts with prediction overlays
- ✅ **Real-time Dashboard**: Web interface showing model performance

### 3. **Portfolio Management**
- ✅ **Trading Actions**: Buy, sell, hold based on model predictions
- ✅ **Multiple Strategies**: Directional and threshold-based trading
- ✅ **Performance Metrics**: Returns, volatility, Sharpe ratio, max drawdown
- ✅ **Backtesting**: Historical performance simulation
- ✅ **Visualization**: Portfolio growth charts and trade history

### 4. **Web Interface**
- ✅ **Portfolio Dashboard**: Real-time portfolio metrics and backtesting
- ✅ **Trading Interface**: AI predictions, technical indicators, trading signals
- ✅ **Analytics Dashboard**: Model comparison and performance analysis
- ✅ **Candlestick Charts**: Interactive price charts with forecasts

---

## 📁 Project Structure

```
A02/
├── code/
│   ├── backend/                          # Python Backend
│   │   ├── lstm_3_horizons.py           # LSTM model training & fine-tuning
│   │   ├── rf_3_horizons.py             # Random Forest model training & warm-start
│   │   ├── adaptive_trainer.py          # Continuous learning orchestrator
│   │   ├── continuous_learning_manager.py  # Model versioning & performance tracking
│   │   ├── portfolio_manager.py         # Portfolio management logic
│   │   ├── portfolio_visualizer.py      # Portfolio visualization
│   │   ├── integrated_trading_system.py # Complete trading system
│   │   ├── feature_extraction.py       # Data fetching & feature engineering
│   │   ├── api_server.py                # Flask REST API server
│   │   ├── monitoring_dashboard.py      # Monitoring web dashboard
│   │   ├── models/                      # Trained model files (.keras, .pkl)
│   │   ├── dataset/                     # Feature data (CSV files)
│   │   ├── metrics/                     # Performance history (CSV)
│   │   ├── portfolio_data/              # Backtest results (JSON)
│   │   ├── venv/                        # Python virtual environment
│   │   └── requirements.txt             # Python dependencies
│   │
│   └── frontend/                        # React Frontend
│       ├── src/
│       │   ├── components/
│       │   │   ├── PortfolioDashboard.js  # Main portfolio dashboard
│       │   │   ├── TradingInterface.js    # Trading interface
│       │   │   ├── BasicDashboard.js     # Analytics dashboard
│       │   │   └── CandlestickChart.js    # Price charts
│       │   ├── App.js                     # Main React app
│       │   └── App.css                    # Global styles
│       ├── public/
│       └── package.json                   # Node.js dependencies
│
└── README.md                              # This file
```

---

## 🔧 Setup Instructions

### Prerequisites

- **Python 3.10+** (3.11 recommended)
- **Node.js 16+** (18+ recommended)
- **npm** or **yarn**
- **Git** (for version control)

---

### Backend Setup

1. **Navigate to backend directory:**
   ```bash
   cd code/backend
   ```

2. **Create virtual environment (if not exists):**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python -c "import tensorflow; import flask; import plotly; print('✅ All packages installed')"
   ```

---

### Frontend Setup

1. **Navigate to frontend directory:**
   ```bash
   cd code/frontend
   ```

2. **Install Node.js dependencies:**
   ```bash
   npm install
   ```

3. **Verify installation:**
   ```bash
   npm list react axios recharts
   ```

---

## 🚀 Running the System

### Step 1: Start Backend API Server

Open **Terminal 1** (PowerShell/Command Prompt):

```bash
cd code/backend
venv\Scripts\activate
python api_server.py
```

**Expected output:**
```
🚀 Starting FinTech Portfolio API Server...
📊 Portfolio Management: Active
🤖 Continuous Learning: Active
🌐 API Server: http://localhost:5000
 * Running on http://127.0.0.1:5000
```

**Keep this terminal running!**

---

### Step 2: Start Frontend Development Server

Open **Terminal 2** (PowerShell/Command Prompt):

```bash
cd code/frontend
npm start
```

**Expected output:**
```
Compiled successfully!
You can now view the app in the browser.
  Local:            http://localhost:3000
```

**Keep this terminal running!**

---

### Step 3: Access the Application

Open your browser and navigate to:
- **Frontend**: `http://localhost:3000`
- **Backend API**: `http://localhost:5000`

---

## 📊 System Components

### Backend Components

#### **1. Model Training**
- **`lstm_3_horizons.py`**: Trains LSTM models for 3 time horizons
  - Supports fine-tuning (loads existing `.keras` models)
  - Saves models in `.keras` format
  - Returns-based prediction (not absolute prices)

- **`rf_3_horizons.py`**: Trains Random Forest models for 3 time horizons
  - Supports warm-start (extends existing trees)
  - Feature weighting for better performance
  - Returns-based prediction

#### **2. Continuous Learning**
- **`adaptive_trainer.py`**: Orchestrates the continuous learning process
  - Checks data freshness (auto-fetches if outdated)
  - Evaluates model performance
  - Triggers retraining when needed
  - Supports `--from-scratch` flag for fresh training

- **`continuous_learning_manager.py`**: Manages model versioning and tracking
  - Saves model versions with timestamps
  - Tracks performance metrics over time
  - Exports metrics for dashboard

#### **3. Portfolio Management**
- **`portfolio_manager.py`**: Core portfolio logic
  - Trade execution (buy/sell/hold)
  - Position sizing and risk management
  - Performance metrics calculation (Sharpe, drawdown, etc.)

- **`integrated_trading_system.py`**: Complete trading system
  - Loads models and generates predictions
  - Executes backtests with different strategies
  - Saves results for visualization

#### **4. API Server**
- **`api_server.py`**: Flask REST API
  - 13 endpoints for data, predictions, learning, portfolio
  - CORS enabled for frontend communication
  - Error handling and logging

---

### Frontend Components

#### **1. Portfolio Dashboard** (`PortfolioDashboard.js`)
- **Overview Tab**: Portfolio metrics, value charts
- **Backtest Tab**: Run backtests with different configurations
- **Performance Tab**: Model accuracy over time
- **Learning Tab**: Continuous learning status, all models & horizons

#### **2. Trading Interface** (`TradingInterface.js`)
- Price charts with historical data
- AI predictions for 1h, 24h, 72h horizons
- Technical indicators (RSI, MACD, MA)
- Trading signals and risk management

#### **3. Analytics Dashboard** (`BasicDashboard.js`)
- Model status overview
- Performance comparison tables
- Candlestick charts with forecasts

#### **4. Candlestick Chart** (`CandlestickChart.js`)
- Interactive candlestick visualization
- Historical and predicted candles
- Color-coded by bullish/bearish
- Forecast horizon selector

---

## 🌐 API Endpoints

### Health & Status
- `GET /api/health` - Health check
- `GET /api/system/status` - Overall system status

### Portfolio Management
- `GET /api/portfolio/status` - Current portfolio status
- `GET /api/portfolio/history` - Portfolio value history
- `POST /api/portfolio/backtest` - Run new backtest

### Continuous Learning
- `GET /api/learning/status` - Learning system status (all models & horizons)
- `GET /api/learning/metrics` - Performance metrics history
- `POST /api/learning/retrain` - Trigger manual retraining

### Data & Predictions
- `GET /api/data/latest` - Latest price data
- `GET /api/data/historical` - Historical data for charts
- `GET /api/predictions/latest` - Latest model predictions

### Model Information
- `GET /api/compare` - Compare model performance
- `GET /api/models` - Get all model information

---

## 🎯 Key Workflows

### **Initial Training (First Time)**

```bash
cd code/backend
venv\Scripts\activate

# Train all models from scratch
python adaptive_trainer.py --from-scratch
```

This will:
1. Fetch latest data
2. Train LSTM models (3 horizons)
3. Train Random Forest models (3 horizons)
4. Save models to `models/` directory
5. Log performance metrics

---

### **Daily Continuous Learning**

```bash
cd code/backend
venv\Scripts\activate

# Run adaptive trainer (checks if retraining needed)
python adaptive_trainer.py
```

This will:
1. Check data freshness (fetches if >1 day old)
2. Evaluate current model performance
3. Retrain models if needed (using fine-tuning/warm-start)
4. Version new models
5. Update performance metrics

**Or use the batch script:**
```bash
.\run_daily_update.bat
```

---

### **Running Backtest**

**Option 1: Via Frontend**
1. Open `http://localhost:3000`
2. Navigate to **Portfolio** → **Backtest** tab
3. Select model type, horizon, strategy
4. Click "Run Backtest"
5. View results

**Option 2: Via Command Line**
```bash
cd code/backend
venv\Scripts\activate

python integrated_trading_system.py --model lstm --horizon 24_hours --strategy directional
```

---

## 📈 Model Performance

### Current Performance (Example)

| Model | Horizon | R² | Direction Accuracy | Status |
|-------|---------|-----|-------------------|--------|
| LSTM | 1_hour | 0.71 | 54.0% | ✅ Good |
| LSTM | 24_hours | 0.71 | 52.0% | ✅ Good |
| LSTM | 72_hours | 0.02 | 50.0% | ⚠️ Low |
| RF | 1_hour | 0.73 | 48.1% | ✅ Good |
| RF | 24_hours | 0.73 | 48.1% | ✅ Good |
| RF | 72_hours | 0.03 | 39.6% | ⚠️ Low |

**Note**: Performance improves with more training data and fine-tuning iterations.

---

## 🐛 Troubleshooting

### Backend Issues

**Problem**: `ModuleNotFoundError`
```bash
# Solution: Activate venv and reinstall
venv\Scripts\activate
pip install -r requirements.txt
```

**Problem**: `Could not deserialize 'keras.metrics.mse'`
```bash
# Solution: Models are saved in .keras format now
# Old .h5 models will be automatically converted
```

**Problem**: API server not starting
```bash
# Check if port 5000 is in use
netstat -ano | findstr :5000
# Kill process if needed, then restart
python api_server.py
```

---

### Frontend Issues

**Problem**: `npm install` fails
```bash
# Clear cache and reinstall
rm -rf node_modules package-lock.json
npm install
```

**Problem**: Frontend can't connect to backend
- Ensure backend is running on `http://127.0.0.1:5000`
- Check browser console for CORS errors
- Verify `API_BASE_URL` in components matches backend URL

**Problem**: Charts not rendering
- Check browser console for errors
- Verify data is being fetched (Network tab)
- Ensure `recharts` is installed: `npm install recharts`

---

### Data Issues

**Problem**: "No data available"
```bash
# Fetch fresh data
cd code/backend
venv\Scripts\activate
python feature_extraction.py
```

**Problem**: Models showing "N/A" in Learning section
```bash
# Train models first
python adaptive_trainer.py --from-scratch
```

---

## 🎓 Quick Start Commands

### **Complete System Startup**

**Terminal 1 (Backend):**
```bash
cd code\backend
venv\Scripts\activate
python api_server.py
```

**Terminal 2 (Frontend):**
```bash
cd code\frontend
npm start
```

**Browser:**
```
http://localhost:3000
```

---

### **Train Models (First Time)**
```bash
cd code\backend
venv\Scripts\activate
python adaptive_trainer.py --from-scratch
```

---

### **Run Daily Updates**
```bash
cd code\backend
venv\Scripts\activate
python adaptive_trainer.py
```

---

## 📝 Important Notes

1. **First Run**: Train models before using the system (`python adaptive_trainer.py --from-scratch`)

2. **Data Updates**: System automatically fetches data up to today when running `adaptive_trainer.py`

3. **Model Formats**: 
   - LSTM: `.keras` format (newer models), `.h5` format (legacy, auto-converted)
   - Random Forest: `.pkl` format

4. **Ports**:
   - Backend API: `http://localhost:5000`
   - Frontend: `http://localhost:3000`
   - Monitoring Dashboard: `http://localhost:5001` (if running `monitoring_dashboard.py`)

5. **Performance**: Models improve over time with continuous learning. Initial training may take 10-15 minutes.

---

## 🎯 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    React Frontend                        │
│  (Portfolio Dashboard, Trading Interface, Analytics)    │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP/REST API
┌────────────────────▼────────────────────────────────────┐
│                  Flask API Server                        │
│  (api_server.py - 13 endpoints)                         │
└────┬──────────────┬──────────────┬──────────────┬───────┘
     │              │              │              │
┌────▼────┐  ┌─────▼─────┐  ┌───▼────┐  ┌─────▼─────┐
│  Models │  │ Portfolio │  │Learning │  │   Data    │
│ (LSTM/  │  │  Manager  │  │ Manager │  │ Extraction│
│   RF)   │  │           │  │         │  │           │
└─────────┘  └───────────┘  └─────────┘  └───────────┘
```

---

## 📦 Dependencies

### Backend (`requirements.txt`)
- `tensorflow>=2.13.0` - LSTM models
- `scikit-learn>=1.3.0` - Random Forest models
- `flask>=2.3.2` - API server
- `flask-cors>=4.0.0` - CORS support
- `pandas>=2.0.0` - Data processing
- `numpy>=1.24.0` - Numerical operations
- `plotly>=5.14.0` - Visualizations
- `kaleido>=0.2.1` - Chart export

### Frontend (`package.json`)
- `react>=18.0.0` - UI framework
- `axios>=1.4.0` - HTTP client
- `recharts>=2.8.0` - Chart library

---

## 🎉 Success Indicators

When everything is working correctly, you should see:

✅ **Backend Terminal:**
```
🚀 Starting FinTech Portfolio API Server...
 * Running on http://127.0.0.1:5000
```

✅ **Frontend Terminal:**
```
Compiled successfully!
webpack compiled with 0 errors
```

✅ **Browser:**
- Navigation bar with 3 views (Portfolio, Trading, Analytics)
- Portfolio metrics displaying
- Charts rendering
- No console errors
- All API calls returning 200 status

---

## 📞 Support

If you encounter issues:

1. **Check logs**: Backend terminal and browser console
2. **Verify dependencies**: `pip list` and `npm list`
3. **Check ports**: Ensure 5000 and 3000 are available
4. **Verify data**: Check `code/backend/dataset/` for data files
5. **Check models**: Verify `code/backend/models/` contains trained models

---

## 📄 License

This project is for educational and research purposes only. Do not use for actual trading decisions without proper risk assessment.

---

**Last Updated**: November 2025  
**Status**: ✅ Production Ready
