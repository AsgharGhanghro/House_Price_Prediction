from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS # type: ignore
import os
import sys
import joblib
import pandas as pd
import numpy as np
import json

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

app = Flask(__name__)
CORS(app)

# Configuration
ARTIFACTS_PATH = os.path.join(current_dir, 'artifacts')
CLIENT_PATH = os.path.join(current_dir, '..', 'client')

# Global variables for model
model = None
label_encoders = None
feature_info = None

def load_artifacts():
    """Load model artifacts"""
    global model, label_encoders, feature_info
    
    try:
        artifacts_path = ARTIFACTS_PATH
        
        # Check if directory exists
        if not os.path.exists(artifacts_path):
            print(f"❌ Artifacts directory not found: {artifacts_path}")
            print("📝 Please run: python generate_artifacts.py")
            return False
        
        model_path = os.path.join(artifacts_path, 'model.pkl')
        encoders_path = os.path.join(artifacts_path, 'label_encoders.pkl')
        feature_info_path = os.path.join(artifacts_path, 'feature_info.pkl')
        
        # Check if files exist
        missing_files = []
        for path, name in [(model_path, 'model.pkl'), 
                          (encoders_path, 'label_encoders.pkl'), 
                          (feature_info_path, 'feature_info.pkl')]:
            if not os.path.exists(path):
                missing_files.append(name)
        
        if missing_files:
            print(f"❌ Missing artifact files: {', '.join(missing_files)}")
            print("📝 Please run: python generate_artifacts.py")
            
            # Show what's in the directory
            if os.path.exists(artifacts_path):
                files = os.listdir(artifacts_path)
                print(f"📁 Files found in artifacts: {files}")
            return False
        
        # Load artifacts
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            
            model = joblib.load(model_path)
            label_encoders = joblib.load(encoders_path)
            feature_info = joblib.load(feature_info_path)
        
        print(f"✅ Model artifacts loaded successfully!")
        print(f"  • Model type: {type(model).__name__}")
        print(f"  • Features: {len(feature_info.get('features', []))} features")
        return True
        
    except Exception as e:
        print(f"❌ Error loading model artifacts: {e}")
        import traceback
        traceback.print_exc()
        return False

def predict_price(area_type, location, total_sqft, bath, balcony, bhk):
    """Predict house price based on input features"""
    try:
        # Load artifacts if not loaded
        if model is None:
            if not load_artifacts():
                return None
        
        # Prepare input data
        input_data = pd.DataFrame({
            'area_type': [area_type],
            'location': [location],
            'total_sqft': [float(total_sqft)],
            'bath': [int(bath)],
            'balcony': [int(balcony)],
            'bhk': [int(bhk)]
        })
        
        # Encode categorical variables
        categorical_cols = ['area_type', 'location']
        for col in categorical_cols:
            if col in input_data.columns and col in label_encoders:
                try:
                    input_data[col] = label_encoders[col].transform(input_data[col])
                except ValueError:
                    # If category is unseen, use the first category
                    default_value = label_encoders[col].classes_[0]
                    input_data[col] = label_encoders[col].transform([default_value])[0]
                    print(f"⚠️  Unknown {col}, using default: '{default_value}'")
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Ensure prediction is reasonable
        prediction = max(0, prediction)
        
        print(f"✅ Prediction: ₹{prediction:.2f} Lakhs")
        return prediction
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return None

def get_available_locations():
    """Get list of available locations"""
    try:
        if label_encoders is None:
            if not load_artifacts():
                return []
        
        if 'location' in label_encoders:
            locations = sorted(label_encoders['location'].classes_.tolist())
            return locations
        return []
    except Exception as e:
        print(f"❌ Error getting locations: {e}")
        return []

def get_area_types():
    """Get list of available area types"""
    try:
        if label_encoders is None:
            if not load_artifacts():
                return []
        
        if 'area_type' in label_encoders:
            area_types = sorted(label_encoders['area_type'].classes_.tolist())
            return area_types
        return []
    except Exception as e:
        print(f"❌ Error getting area types: {e}")
        return []

# Routes
@app.route('/')
def serve_client():
    """Serve the main client application"""
    try:
        return send_from_directory(CLIENT_PATH, 'index.html')
    except Exception as e:
        return f"Error serving client: {e}", 500

@app.route('/<path:path>')
def serve_static_files(path):
    """Serve static files from client directory"""
    try:
        return send_from_directory(CLIENT_PATH, path)
    except Exception as e:
        return f"Error serving file: {e}", 404

@app.route('/api/locations', methods=['GET'])
def api_locations():
    """Get available locations"""
    try:
        locations = get_available_locations()
        return jsonify({
            'success': True,
            'locations': locations
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/area_types', methods=['GET'])
def api_area_types():
    """Get available area types"""
    try:
        area_types = get_area_types()
        return jsonify({
            'success': True,
            'area_types': area_types
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/predict', methods=['POST'])
def api_predict():
    """Predict house price"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No JSON data received'
            }), 400
        
        # Validate required fields
        required_fields = ['area_type', 'location', 'total_sqft', 'bath', 'balcony', 'bhk']
        for field in required_fields:
            if field not in data or data[field] in [None, '']:
                return jsonify({
                    'success': False,
                    'error': f'Missing required field: {field}'
                }), 400
        
        # Convert and validate numerical fields
        try:
            total_sqft = float(data['total_sqft'])
            bath = int(data['bath'])
            balcony = int(data['balcony'])
            bhk = int(data['bhk'])
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Invalid numerical values'
            }), 400
        
        if total_sqft <= 0 or bath <= 0 or balcony < 0 or bhk <= 0:
            return jsonify({
                'success': False,
                'error': 'All numerical values must be positive'
            }), 400

        # Make prediction
        prediction = predict_price(
            area_type=data['area_type'],
            location=data['location'],
            total_sqft=total_sqft,
            bath=bath,
            balcony=balcony,
            bhk=bhk
        )
        
        if prediction is None:
            return jsonify({
                'success': False,
                'error': 'Prediction failed. Please ensure the model artifacts exist.'
            }), 500

        return jsonify({
            'success': True,
            'prediction': round(float(prediction), 2),
            'message': 'Price prediction generated successfully'
        })

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500

@app.route('/api/model_info', methods=['GET'])
def api_model_info():
    """Get model information"""
    try:
        if feature_info is None:
            if not load_artifacts():
                return jsonify({
                    'success': False,
                    'error': 'Model not loaded'
                }), 500
        
        return jsonify({
            'success': True,
            'model_info': feature_info
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_loaded = model is not None
    return jsonify({
        'status': 'healthy' if model_loaded else 'degraded',
        'model_loaded': model_loaded,
        'service': 'Sindh House Price Predictor',
        'artifacts_path': ARTIFACTS_PATH,
        'client_path': CLIENT_PATH
    })

@app.route('/api/debug', methods=['GET'])
def debug_info():
    """Debug information endpoint"""
    info = {
        'current_directory': os.getcwd(),
        'artifacts_path': ARTIFACTS_PATH,
        'client_path': CLIENT_PATH,
        'artifacts_exists': os.path.exists(ARTIFACTS_PATH),
        'client_exists': os.path.exists(CLIENT_PATH),
        'model_loaded': model is not None
    }
    
    if os.path.exists(ARTIFACTS_PATH):
        info['artifacts_files'] = os.listdir(ARTIFACTS_PATH)
    
    if os.path.exists(CLIENT_PATH):
        info['client_files'] = os.listdir(CLIENT_PATH)
    
    return jsonify(info)

def initialize_server():
    """Initialize the server"""
    print("🚀 Initializing Sindh House Price Predictor Server...")
    print(f"📁 Artifacts path: {ARTIFACTS_PATH}")
    print(f"📁 Client path: {CLIENT_PATH}")
    
    # Check paths
    if not os.path.exists(ARTIFACTS_PATH):
        print(f"❌ Artifacts directory not found: {ARTIFACTS_PATH}")
        print("📝 Please run: python generate_artifacts.py")
        return False
    
    if not os.path.exists(CLIENT_PATH):
        print(f"❌ Client directory not found: {CLIENT_PATH}")
        return False
    
    # Load model
    if not load_artifacts():
        print("❌ Failed to load model artifacts")
        print("📝 Please run: python generate_artifacts.py")
        return False
    
    print("✅ Model artifacts loaded successfully!")
    
    # Test prediction
    print("🧪 Testing prediction...")
    test_pred = predict_price(
        area_type='Super built-up  Area',
        location='Clifton',
        total_sqft=1200,
        bath=2,
        balcony=1,
        bhk=2
    )
    
    if test_pred:
        print(f"✅ Test prediction: ₹{test_pred:.2f} Lakhs")
    else:
        print("❌ Test prediction failed")
        return False
    
    return True

if __name__ == '__main__':
    if initialize_server():
        print("\n🌐 Server starting on http://localhost:5000")
        print("📱 Access the application in your browser")
        print("⏹️  Press Ctrl+C to stop the server\n")
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        print("💥 Server initialization failed!")
        sys.exit(1)