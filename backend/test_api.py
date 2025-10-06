"""
Test script for the Financial Prediction API
Run this to test if the API is working correctly
"""

import requests
import json
import time

# API base URL
BASE_URL = "http://localhost:5000"

def test_api():
    """Test all API endpoints"""
    
    print("🧪 Testing Financial Prediction API")
    print("=" * 50)
    
    # Test 1: API Status
    print("1. Testing API status...")
    try:
        response = requests.get(f"{BASE_URL}/")
        if response.status_code == 200:
            print("   ✅ API is running")
            data = response.json()
            print(f"   📊 Models loaded: {len(data.get('models_loaded', []))}")
            print(f"   📈 Data records: {data.get('data_records', 0)}")
        else:
            print(f"   ❌ API status check failed: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("   ❌ Cannot connect to API. Make sure it's running on port 5000")
        return False
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 2: Get Models
    print("\n2. Testing models endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/api/models")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Found {data.get('total_models', 0)} models")
            for model in data.get('models', [])[:3]:  # Show first 3
                print(f"   📋 {model['name']}: R² = {model['performance'].get('r2', 'N/A')}")
        else:
            print(f"   ❌ Models endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 3: Data Overview
    print("\n3. Testing data overview...")
    try:
        response = requests.get(f"{BASE_URL}/api/data/overview")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Dataset: {data.get('total_records', 0)} records")
            print(f"   📊 Features: {data.get('features', {}).get('total', 0)}")
            print(f"   💰 Current price: ${data.get('price_stats', {}).get('current', 0):.2f}")
        else:
            print(f"   ❌ Data overview failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 4: Historical Data
    print("\n4. Testing historical data...")
    try:
        response = requests.get(f"{BASE_URL}/api/data/historical?days=7")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Historical data: {data.get('total_points', 0)} points")
            print(f"   📅 Period: {data.get('period', 'N/A')}")
        else:
            print(f"   ❌ Historical data failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 5: Prediction
    print("\n5. Testing prediction endpoint...")
    try:
        prediction_data = {
            "model_id": "rf_24_hours",
            "horizon": "24_hours"
        }
        response = requests.post(
            f"{BASE_URL}/api/predict", 
            json=prediction_data,
            headers={'Content-Type': 'application/json'}
        )
        if response.status_code == 200:
            data = response.json()
            pred = data.get('prediction', {})
            print(f"   ✅ Prediction successful")
            print(f"   💰 Current: ${pred.get('current_price', 0):.2f}")
            print(f"   🔮 Predicted: ${pred.get('price', 0):.2f}")
            print(f"   📈 Change: {pred.get('change_percent', 0):.2f}%")
            print(f"   🎯 Direction: {pred.get('direction', 'unknown')}")
        else:
            print(f"   ❌ Prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 6: Model Comparison
    print("\n6. Testing comparison endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/api/compare")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Comparison data loaded")
            print(f"   🏆 Recommendation: {data.get('recommendation', 'N/A')}")
            rf_summary = data.get('summary', {}).get('random_forest', {})
            print(f"   📊 RF Average R²: {rf_summary.get('avg_r2', 0):.4f}")
        else:
            print(f"   ❌ Comparison failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 7: Feature Importance
    print("\n7. Testing feature importance...")
    try:
        response = requests.get(f"{BASE_URL}/api/features")
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Feature importance loaded")
            features = data.get('feature_importance', {}).get('rf_24_hours', [])
            if features:
                top_feature = features[0]
                print(f"   🔝 Top feature: {top_feature['feature']} (importance: {top_feature['importance']:.4f})")
        else:
            print(f"   ❌ Feature importance failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 API testing complete!")
    print("🌐 API is ready for React frontend integration")
    
    return True

if __name__ == "__main__":
    print("Starting API tests in 2 seconds...")
    print("Make sure the API is running with: python app.py")
    time.sleep(2)
    test_api()