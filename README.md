# Financial Prediction System 📈

A comprehensive financial prediction system using LSTM and Random Forest models for Bitcoin price forecasting with an interactive React frontend and Flask API backend.

## 🎯 Features

- **Dual Model Architecture**: LSTM and Random Forest models for comparison
- **Multiple Time Horizons**: 1 hour, 24 hours, and 72 hours predictions
- **Interactive Web Interface**: React-based dashboard with candlestick charts
- **Advanced Trading Interface**: Professional trading dashboard with technical indicators
- **REST API**: Flask backend serving model predictions and historical data
- **Real-time Data**: Bitcoin price data and sentiment analysis integration

## 🏗️ Project Structure

```
code/
├── backend/                 # Flask API server
│   ├── app.py              # Main Flask application
│   ├── lstm_3_horizons.py  # LSTM model training
│   ├── rf_3_horizons.py    # Random Forest model training
│   ├── requirements.txt    # Python dependencies
│   ├── models/             # Trained model files
│   ├── dataset/            # Data files
│   └── venv/               # Python virtual environment
├── frontend/               # React web application
│   ├── src/
│   │   ├── components/     # React components
│   │   │   ├── BasicDashboard.js
│   │   │   ├── CandlestickChart.js
│   │   │   └── TradingInterface.js
│   │   └── App.js
│   ├── package.json        # Node.js dependencies
│   └── public/
└── README.md               # This file
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **Node.js 16+**
- **npm or yarn**

### 1. Backend Setup

1. **Navigate to backend directory:**
   ```bash
   cd backend
   ```

2. **Create and activate virtual environment:**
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

4. **Run the Flask server:**
   ```bash
   python app.py
   ```

   The backend will start on `http://127.0.0.1:5000`

### 2. Frontend Setup

1. **Navigate to frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install Node.js dependencies:**
   ```bash
   npm install
   ```

3. **Start the React development server:**
   ```bash
   npm start
   ```

   The frontend will start on `http://localhost:3000`

## 🔧 Backend Requirements (requirements.txt)

```
# Core dependencies
numpy>=1.24.0
pandas>=2.0.0
yfinance>=0.2.0

# Flask API dependencies
flask==2.3.2
flask-cors==4.0.0
python-dotenv==1.0.0

# News sentiment analysis
nltk>=3.8.0
feedparser>=6.0.0

# Database
pymongo>=4.15.0
dnspython>=2.8.0

# Machine Learning
scikit-learn>=1.3.0
tensorflow>=2.13.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.1
```

## 🌐 API Endpoints

The Flask backend provides the following endpoints:

- **GET** `/` - API status and health check
- **GET** `/api/models` - List of available models and their performance
- **GET** `/api/data/historical` - Historical Bitcoin price data
- **GET** `/api/compare` - Model comparison metrics
- **GET** `/api/features` - Feature importance data
- **POST** `/api/predict` - Generate predictions for specific horizons

## 📊 Model Performance

### Random Forest Models
- **1 Hour**: R² = 0.565, RMSE = 2426.85, Accuracy = 52.8%
- **24 Hours**: R² = 0.574, RMSE = 2402.85, Accuracy = 50.9%
- **72 Hours**: R² = 0.206, RMSE = 3226.29, Accuracy = 46.2%

### LSTM Models
- **1 Hour**: R² = -27.26, RMSE = 19571.26, Accuracy = 54.4%
- **24 Hours**: R² = -6.39, RMSE = 10004.86, Accuracy = 50.9%
- **72 Hours**: R² = -5.13, RMSE = 9112.41, Accuracy = 56.1%

## 🎨 Frontend Features

### Dashboard Components

1. **Overview Tab**
   - Model status and performance metrics
   - API connection status
   - Real-time system information

2. **Price Charts & Forecasts**
   - Interactive candlestick charts
   - Historical price data visualization
   - Model prediction overlays
   - Multiple timeframe support

3. **Trading Interface**
   - Professional trading dashboard
   - Technical indicators (RSI, MACD, Moving Averages)
   - Trading signals and recommendations
   - Risk management metrics
   - Market data and statistics

## 🛠️ Development Commands

### Backend Development
```bash
# Activate virtual environment
cd backend
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Run Flask server
python app.py

# Train models (if needed)
python lstm_3_horizons.py
python rf_3_horizons.py
```

### Frontend Development
```bash
# Install dependencies
cd frontend
npm install

# Start development server
npm start

# Build for production
npm run build

# Run tests
npm test
```

## 🔍 Troubleshooting

### Common Issues

1. **Backend not starting:**
   - Ensure virtual environment is activated
   - Check if all dependencies are installed: `pip list`
   - Verify Python version: `python --version`

2. **Frontend compilation errors:**
   - Clear node_modules: `rm -rf node_modules && npm install`
   - Check Node.js version: `node --version`
   - Restart development server: `npm start`

3. **Connection errors between frontend and backend:**
   - Ensure backend is running on `http://127.0.0.1:5000`
   - Check CORS settings in Flask app
   - Verify API endpoints are accessible

4. **Model loading errors:**
   - Ensure model files exist in `backend/models/` directory
   - Check TensorFlow/Keras compatibility
   - Verify dataset files are in `backend/dataset/`

### Port Configuration

- **Backend**: Flask runs on port 5000
- **Frontend**: React development server runs on port 3000
- **MongoDB**: Default port 27017 (if using database features)

## 📝 Usage Notes

1. **First Run**: The system will automatically load pre-trained models. If models are missing, run the training scripts first.

2. **Data Updates**: The system uses historical Bitcoin data. For real-time predictions, ensure yfinance is properly configured.

3. **Performance**: Random Forest models generally perform better than LSTM for this dataset and timeframes.

4. **Browser Compatibility**: Tested on Chrome, Firefox, and Edge. Some features may not work on older browsers.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is for educational purposes. Please ensure compliance with financial data usage policies.

---

**Note**: This system is for educational and research purposes only. Do not use for actual trading decisions without proper risk assessment and additional validation.