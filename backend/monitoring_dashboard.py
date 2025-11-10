"""
Real-time Monitoring Dashboard for Continuous Learning System
Web-based dashboard to monitor model performance, retraining events, and metrics
"""

from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from continuous_learning_manager import ContinuousLearningManager
from adaptive_trainer import AdaptiveTrainer
from candlestick_visualizer import CandlestickVisualizer

app = Flask(__name__)
CORS(app)

# Global configuration
SYMBOL = "BTC_USD"
BASE_DIR = Path(".")


@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('dashboard.html', symbol=SYMBOL)


@app.route('/api/metrics/summary')
def get_metrics_summary():
    """Get summary of all model metrics"""
    try:
        cl_manager = ContinuousLearningManager(symbol=SYMBOL, base_dir=BASE_DIR)
        summary = cl_manager.get_performance_summary()
        
        if len(summary) == 0:
            return jsonify({
                'status': 'success',
                'data': {},
                'message': 'No metrics available yet'
            })
        
        # Convert to dict
        summary_dict = summary.to_dict(orient='index')
        
        return jsonify({
            'status': 'success',
            'data': summary_dict,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/metrics/history')
def get_metrics_history():
    """Get historical metrics for all models"""
    try:
        cl_manager = ContinuousLearningManager(symbol=SYMBOL, base_dir=BASE_DIR)
        history = cl_manager.performance_history
        
        if len(history) == 0:
            return jsonify({
                'status': 'success',
                'data': [],
                'message': 'No history available yet'
            })
        
        # Convert to records
        history_records = history.to_dict(orient='records')
        
        return jsonify({
            'status': 'success',
            'data': history_records,
            'count': len(history_records),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/metrics/latest')
def get_latest_metrics():
    """Get latest metrics for all models"""
    try:
        cl_manager = ContinuousLearningManager(symbol=SYMBOL, base_dir=BASE_DIR)
        history = cl_manager.performance_history
        
        if len(history) == 0:
            return jsonify({
                'status': 'success',
                'data': {},
                'message': 'No metrics available yet'
            })
        
        # Get latest for each model/horizon combo
        latest_metrics = {}
        for model_type in ['lstm', 'rf']:
            latest_metrics[model_type] = {}
            for horizon in ['1_hour', '24_hours', '72_hours']:
                mask = (history['model_type'] == model_type) & \
                       (history['horizon'] == horizon)
                model_history = history[mask]
                
                if len(model_history) > 0:
                    latest = model_history.iloc[-1].to_dict()
                    latest_metrics[model_type][horizon] = latest
        
        return jsonify({
            'status': 'success',
            'data': latest_metrics,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/retraining/log')
def get_retraining_log():
    """Get retraining event log"""
    try:
        cl_manager = ContinuousLearningManager(symbol=SYMBOL, base_dir=BASE_DIR)
        log = cl_manager.retraining_log
        
        return jsonify({
            'status': 'success',
            'data': log,
            'count': len(log),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/retraining/evaluate')
def evaluate_retraining():
    """Evaluate if models need retraining"""
    try:
        trainer = AdaptiveTrainer(symbol=SYMBOL, base_dir=BASE_DIR)
        evaluation = trainer.evaluate_current_models()
        
        return jsonify({
            'status': 'success',
            'data': evaluation,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/retraining/trigger', methods=['POST'])
def trigger_retraining():
    """Manually trigger adaptive retraining"""
    try:
        data = request.get_json() or {}
        model_types = data.get('model_types', ['lstm', 'rf'])
        force = data.get('force', False)
        
        trainer = AdaptiveTrainer(symbol=SYMBOL, base_dir=BASE_DIR)
        results = trainer.adaptive_retrain(model_types=model_types, force=force)
        
        return jsonify({
            'status': 'success',
            'data': results,
            'message': 'Retraining completed successfully',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/data/fetch', methods=['POST'])
def fetch_new_data():
    """Fetch new data from sources"""
    try:
        trainer = AdaptiveTrainer(symbol=SYMBOL, base_dir=BASE_DIR)
        success = trainer.fetch_new_data(force_refresh=True)
        
        return jsonify({
            'status': 'success',
            'data_fetched': success,
            'message': 'Data fetch completed',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/visualizations/candlestick/<model_type>/<horizon>')
def get_candlestick_url(model_type, horizon):
    """Get URL for candlestick visualization"""
    try:
        filename = f"candlestick_{model_type}_{SYMBOL}_{horizon}.html"
        file_path = BASE_DIR / "plots" / filename
        
        if file_path.exists():
            return jsonify({
                'status': 'success',
                'url': f'/static/plots/{filename}',
                'exists': True
            })
        else:
            return jsonify({
                'status': 'success',
                'url': None,
                'exists': False,
                'message': 'Visualization not found. Run training first.'
            })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'monitoring_dashboard',
        'timestamp': datetime.now().isoformat()
    })


def create_dashboard_html():
    """Create HTML template for dashboard"""
    templates_dir = Path("templates")
    templates_dir.mkdir(exist_ok=True)
    
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Continuous Learning Dashboard - {{ symbol }}</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }
        .container { 
            max-width: 1400px; 
            margin: 0 auto; 
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        h1 { 
            color: #667eea; 
            margin-bottom: 10px;
            font-size: 2.5em;
        }
        .subtitle {
            color: #666;
            margin-bottom: 30px;
            font-size: 1.1em;
        }
        .status-bar {
            display: flex;
            gap: 20px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }
        .status-card {
            flex: 1;
            min-width: 200px;
            padding: 20px;
            border-radius: 10px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        .status-card h3 {
            font-size: 0.9em;
            opacity: 0.9;
            margin-bottom: 10px;
        }
        .status-card .value {
            font-size: 2em;
            font-weight: bold;
        }
        .section {
            margin-bottom: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        .section h2 {
            color: #667eea;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #667eea;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        .metric-card {
            padding: 15px;
            background: white;
            border-radius: 8px;
            border-left: 4px solid #667eea;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        }
        .metric-card h4 {
            color: #555;
            margin-bottom: 10px;
            font-size: 0.9em;
            text-transform: uppercase;
        }
        .metric-value {
            font-size: 1.8em;
            font-weight: bold;
            color: #667eea;
        }
        .metric-label {
            font-size: 0.85em;
            color: #999;
            margin-top: 5px;
        }
        .btn {
            padding: 12px 24px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 1em;
            font-weight: 600;
            transition: all 0.3s;
            margin-right: 10px;
            margin-bottom: 10px;
        }
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
        }
        .btn-secondary {
            background: #6c757d;
            color: white;
        }
        .btn-secondary:hover {
            background: #5a6268;
        }
        .loading {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(255,255,255,.3);
            border-radius: 50%;
            border-top-color: white;
            animation: spin 1s ease-in-out infinite;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        .log-entry {
            padding: 10px;
            margin-bottom: 10px;
            background: white;
            border-radius: 5px;
            border-left: 3px solid #28a745;
        }
        .log-time {
            font-size: 0.85em;
            color: #999;
        }
        .alert {
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        .alert-info {
            background: #d1ecf1;
            border-left: 4px solid #0c5460;
            color: #0c5460;
        }
        .alert-success {
            background: #d4edda;
            border-left: 4px solid #155724;
            color: #155724;
        }
        #lastUpdate {
            font-size: 0.9em;
            color: #666;
            margin-top: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Continuous Learning Dashboard</h1>
        <p class="subtitle">Real-time monitoring for {{ symbol }} prediction models</p>
        
        <div class="status-bar">
            <div class="status-card">
                <h3>LSTM Models</h3>
                <div class="value" id="lstmStatus">-</div>
            </div>
            <div class="status-card">
                <h3>Random Forest</h3>
                <div class="value" id="rfStatus">-</div>
            </div>
            <div class="status-card">
                <h3>Total Versions</h3>
                <div class="value" id="totalVersions">-</div>
            </div>
            <div class="status-card">
                <h3>Last Retrain</h3>
                <div class="value" id="lastRetrain" style="font-size: 1.2em;">-</div>
            </div>
        </div>
        
        <div class="section">
            <h2>📊 Latest Model Performance</h2>
            <div class="metrics-grid" id="metricsGrid">
                <div class="alert alert-info">Loading metrics...</div>
            </div>
        </div>
        
        <div class="section">
            <h2>🔄 Adaptive Retraining</h2>
            <button class="btn btn-primary" onclick="evaluateModels()">
                Evaluate Models
            </button>
            <button class="btn btn-primary" onclick="triggerRetrain(false)">
                Smart Retrain
            </button>
            <button class="btn btn-secondary" onclick="triggerRetrain(true)">
                Force Retrain All
            </button>
            <button class="btn btn-secondary" onclick="fetchNewData()">
                Fetch New Data
            </button>
            <div id="retrainStatus"></div>
        </div>
        
        <div class="section">
            <h2>📝 Recent Retraining Events</h2>
            <div id="retrainingLog">
                <div class="alert alert-info">Loading events...</div>
            </div>
        </div>
        
        <div id="lastUpdate"></div>
    </div>
    
    <script>
        // Auto-refresh every 30 seconds
        setInterval(loadDashboard, 30000);
        
        // Load on page load
        window.onload = loadDashboard;
        
        async function loadDashboard() {
            await Promise.all([
                loadLatestMetrics(),
                loadRetrainingLog(),
                loadSummary()
            ]);
            document.getElementById('lastUpdate').textContent = 
                'Last updated: ' + new Date().toLocaleTimeString();
        }
        
        async function loadLatestMetrics() {
            try {
                const response = await fetch('/api/metrics/latest');
                const result = await response.json();
                
                if (result.status === 'success' && result.data) {
                    displayMetrics(result.data);
                }
            } catch (error) {
                console.error('Error loading metrics:', error);
            }
        }
        
        function displayMetrics(data) {
            const grid = document.getElementById('metricsGrid');
            grid.innerHTML = '';
            
            for (const [modelType, horizons] of Object.entries(data)) {
                for (const [horizon, metrics] of Object.entries(horizons)) {
                    const card = document.createElement('div');
                    card.className = 'metric-card';
                    card.innerHTML = `
                        <h4>${modelType.toUpperCase()} - ${horizon.replace('_', ' ')}</h4>
                        <div class="metric-value">R² ${(metrics.r2 || 0).toFixed(3)}</div>
                        <div class="metric-label">
                            RMSE: $${(metrics.rmse || 0).toFixed(2)} | 
                            Direction: ${(metrics.direction_accuracy || 0).toFixed(1)}%
                        </div>
                    `;
                    grid.appendChild(card);
                }
            }
            
            if (grid.children.length === 0) {
                grid.innerHTML = '<div class="alert alert-info">No metrics available. Run training first.</div>';
            }
        }
        
        async function loadRetrainingLog() {
            try {
                const response = await fetch('/api/retraining/log');
                const result = await response.json();
                
                if (result.status === 'success') {
                    displayRetrainingLog(result.data);
                }
            } catch (error) {
                console.error('Error loading log:', error);
            }
        }
        
        function displayRetrainingLog(log) {
            const container = document.getElementById('retrainingLog');
            container.innerHTML = '';
            
            if (log.length === 0) {
                container.innerHTML = '<div class="alert alert-info">No retraining events yet</div>';
                return;
            }
            
            // Show last 10 events
            log.slice(-10).reverse().forEach(event => {
                const entry = document.createElement('div');
                entry.className = 'log-entry';
                const timestamp = new Date(event.timestamp).toLocaleString();
                entry.innerHTML = `
                    <div><strong>${event.model_type.toUpperCase()} ${event.horizon}</strong></div>
                    <div>Reason: ${event.reason}</div>
                    <div class="log-time">${timestamp}</div>
                `;
                container.appendChild(entry);
            });
        }
        
        async function loadSummary() {
            try {
                const response = await fetch('/api/metrics/history');
                const result = await response.json();
                
                if (result.status === 'success' && result.data) {
                    const data = result.data;
                    
                    // Count models
                    const lstmCount = data.filter(m => m.model_type === 'lstm').length;
                    const rfCount = data.filter(m => m.model_type === 'rf').length;
                    
                    document.getElementById('lstmStatus').textContent = lstmCount + ' versions';
                    document.getElementById('rfStatus').textContent = rfCount + ' versions';
                    document.getElementById('totalVersions').textContent = data.length;
                    
                    if (data.length > 0) {
                        const latest = data[data.length - 1];
                        const date = new Date(latest.timestamp);
                        document.getElementById('lastRetrain').textContent = 
                            date.toLocaleDateString();
                    }
                }
            } catch (error) {
                console.error('Error loading summary:', error);
            }
        }
        
        async function triggerRetrain(force) {
            const btn = event.target;
            btn.disabled = true;
            btn.innerHTML = '<span class="loading"></span> Retraining...';
            
            try {
                const response = await fetch('/api/retraining/trigger', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ force: force, model_types: ['lstm', 'rf'] })
                });
                
                const result = await response.json();
                
                if (result.status === 'success') {
                    document.getElementById('retrainStatus').innerHTML = 
                        '<div class="alert alert-success">✅ Retraining completed successfully!</div>';
                    setTimeout(loadDashboard, 2000);
                } else {
                    document.getElementById('retrainStatus').innerHTML = 
                        '<div class="alert alert-danger">❌ Error: ' + result.message + '</div>';
                }
            } catch (error) {
                document.getElementById('retrainStatus').innerHTML = 
                    '<div class="alert alert-danger">❌ Error: ' + error.message + '</div>';
            } finally {
                btn.disabled = false;
                btn.innerHTML = force ? 'Force Retrain All' : 'Smart Retrain';
            }
        }
        
        async function evaluateModels() {
            try {
                const response = await fetch('/api/retraining/evaluate');
                const result = await response.json();
                
                if (result.status === 'success') {
                    let html = '<div class="alert alert-info" style="margin-top: 15px;">';
                    html += '<strong>Evaluation Results:</strong><br>';
                    for (const [key, value] of Object.entries(result.data)) {
                        const icon = value.should_retrain ? '⚠️' : '✅';
                        html += `${icon} ${key}: ${value.reason}<br>`;
                    }
                    html += '</div>';
                    document.getElementById('retrainStatus').innerHTML = html;
                }
            } catch (error) {
                console.error('Error evaluating models:', error);
            }
        }
        
        async function fetchNewData() {
            const btn = event.target;
            btn.disabled = true;
            btn.innerHTML = '<span class="loading"></span> Fetching...';
            
            try {
                const response = await fetch('/api/data/fetch', { method: 'POST' });
                const result = await response.json();
                
                if (result.status === 'success') {
                    document.getElementById('retrainStatus').innerHTML = 
                        '<div class="alert alert-success">✅ Data fetch completed!</div>';
                }
            } catch (error) {
                document.getElementById('retrainStatus').innerHTML = 
                    '<div class="alert alert-danger">❌ Error fetching data</div>';
            } finally {
                btn.disabled = false;
                btn.innerHTML = 'Fetch New Data';
            }
        }
    </script>
</body>
</html>
    """
    
    with open(templates_dir / "dashboard.html", "w", encoding='utf-8') as f:
        f.write(html_content)
    
    print("✅ Dashboard HTML template created")


def main():
    """Run the monitoring dashboard"""
    # Create HTML template
    create_dashboard_html()
    
    print("🚀 Starting Monitoring Dashboard...")
    print(f"📊 Dashboard URL: http://localhost:5001")
    print(f"📈 Symbol: {SYMBOL}")
    print("\nPress Ctrl+C to stop\n")
    
    app.run(host='0.0.0.0', port=5001, debug=True)


if __name__ == "__main__":
    main()

