import os
import sys
import webbrowser
import threading
import time
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS # type: ignore
import joblib
import pandas as pd
import numpy as np

class HousePricePredictor:
    def __init__(self):
        
        self.app = Flask(__name__)
        CORS(self.app)
        
        # Configuration
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.artifacts_path = os.path.join(self.current_dir, 'server', 'artifacts')
        self.client_path = os.path.join(self.current_dir, 'client')
        
        # Model variables
        self.model = None
        self.label_encoders = None
        self.feature_info = None
        
        # Setup routes
        self.setup_routes()

        
    
    def load_artifacts(self):
        """Load model artifacts"""
        try:
            model_path = os.path.join(self.artifacts_path, 'model.pkl')
            encoders_path = os.path.join(self.artifacts_path, 'label_encoders.pkl')
            feature_info_path = os.path.join(self.artifacts_path, 'feature_info.pkl')
            
            # Check if files exist
            if not all(os.path.exists(path) for path in [model_path, encoders_path, feature_info_path]):
                print(f"❌ Missing artifact files in: {self.artifacts_path}")
                print(f"📁 Files found: {os.listdir(self.artifacts_path) if os.path.exists(self.artifacts_path) else 'Directory not found'}")
                return False
            
            # Suppress version warnings
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                
                self.model = joblib.load(model_path)
                self.label_encoders = joblib.load(encoders_path)
                self.feature_info = joblib.load(feature_info_path)
            
            print(f"✅ Model artifacts loaded from {self.artifacts_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model artifacts: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict_price(self, area_type, location, total_sqft, bath, balcony, bhk):
        """Predict house price based on input features"""
        try:
            # Load artifacts if not loaded
            if self.model is None:
                if not self.load_artifacts():
                    return None
            
            # Prepare input data
            input_data = pd.DataFrame({
                'area_type': [area_type],
                'location': [location],
                'total_sqft_clean': [total_sqft],
                'bath': [bath],
                'balcony': [balcony],
                'bhk': [bhk]
            })
            
            # Encode categorical variables
            categorical_cols = ['area_type', 'location']
            for col in categorical_cols:
                if col in input_data.columns and col in self.label_encoders:
                    try:
                        input_data[col] = self.label_encoders[col].transform(input_data[col])
                    except ValueError:
                        # If category is unseen, use the first category
                        default_value = self.label_encoders[col].classes_[0]
                        input_data[col] = self.label_encoders[col].transform([default_value])[0]
                        print(f"⚠️  Unknown {col}, using default: '{default_value}'")
            
            # Make prediction
            prediction = self.model.predict(input_data)[0]
            
            # Ensure prediction is reasonable
            prediction = max(0, prediction)
            
            print(f"✅ Prediction successful: RS{prediction:.2f} Lakhs")
            return prediction
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_available_locations(self):
        """Get list of available locations"""
        try:
            if self.label_encoders is None:
                if not self.load_artifacts():
                    return []
            
            if 'location' in self.label_encoders:
                locations = sorted(self.label_encoders['location'].classes_.tolist())
                return locations
            return []
        except Exception as e:
            print(f"❌ Error getting locations: {e}")
            return []
    
    def get_area_types(self):
        """Get list of available area types"""
        try:
            if self.label_encoders is None:
                if not self.load_artifacts():
                    return []
            
            if 'area_type' in self.label_encoders:
                area_types = sorted(self.label_encoders['area_type'].classes_.tolist())
                return area_types
            return []
        except Exception as e:
            print(f"❌ Error getting area types: {e}")
            return []
    
    def get_model_info(self):
        """Get information about the trained model"""
        try:
            if self.model is None:
                if not self.load_artifacts():
                    return None
            
            info = {
                'model_type': type(self.model).__name__,
                'features': self.feature_info['features'],
                'categorical_features': self.feature_info['categorical_features'],
                'target': self.feature_info['target']
            }
            
            if hasattr(self.model, 'feature_importances_'):
                info['feature_importance'] = dict(zip(
                    self.feature_info['features'], 
                    self.model.feature_importances_
                ))
            
            return info
        except Exception as e:
            print(f"❌ Error getting model info: {e}")
            return None
    
    def setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def serve_client():
            """Serve the main client application"""
            try:
                return send_from_directory(self.client_path, 'index.html')
            except Exception as e:
                return f"""
                <html>
                    <body style="font-family: Arial, sans-serif; padding: 20px;">
                        <h1>🏠 Sindh House Price Predictor</h1>
                        <h2>Error serving client</h2>
                        <p><strong>Error:</strong> {e}</p>
                        <p><strong>Client path:</strong> {self.client_path}</p>
                        <p><strong>Client exists:</strong> {os.path.exists(self.client_path)}</p>
                        <hr>
                        <h3>Debug Information:</h3>
                        <p><strong>Current directory:</strong> {os.getcwd()}</p>
                        <p><strong>Artifacts path:</strong> {self.artifacts_path}</p>
                        <p><strong>Artifacts exists:</strong> {os.path.exists(self.artifacts_path)}</p>
                        <p><strong>Model loaded:</strong> {self.model is not None}</p>
                    </body>
                </html>
                """, 500
        
        @self.app.route('/<path:path>')
        def serve_static_files(path):
            """Serve static files from client directory"""
            try:
                return send_from_directory(self.client_path, path)
            except Exception as e:
                return f"Error serving file {path}: {e}", 404
        
        @self.app.route('/api/locations', methods=['GET'])
        def api_locations():
            """Get available locations"""
            try:
                locations = self.get_available_locations()
                return jsonify({
                    'success': True,
                    'locations': locations
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/area_types', methods=['GET'])
        def api_area_types():
            """Get available area types"""
            try:
                area_types = self.get_area_types()
                return jsonify({
                    'success': True,
                    'area_types': area_types
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/predict', methods=['POST'])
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
                prediction = self.predict_price(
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
                        'error': 'Prediction failed'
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
        
        @self.app.route('/api/model_info', methods=['GET'])
        def api_model_info():
            """Get model information"""
            try:
                model_info = self.get_model_info()
                
                if model_info is None:
                    return jsonify({
                        'success': False,
                        'error': 'Model not loaded'
                    }), 500
                
                return jsonify({
                    'success': True,
                    'model_info': model_info
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/health', methods=['GET'])
        def health_check():
            """Health check endpoint"""
            model_loaded = self.model is not None
            return jsonify({
                'status': 'healthy',
                'model_loaded': model_loaded,
                'service': 'Sindh House Price Predictor',
                'client_path': self.client_path,
                'artifacts_path': self.artifacts_path
            })
        
        @self.app.route('/api/debug', methods=['GET'])
        def debug_info():
            """Debug information endpoint"""
            info = {
                'current_directory': os.getcwd(),
                'artifacts_path': self.artifacts_path,
                'client_path': self.client_path,
                'artifacts_exists': os.path.exists(self.artifacts_path),
                'client_exists': os.path.exists(self.client_path),
                'model_loaded': self.model is not None
            }
            
            if os.path.exists(self.artifacts_path):
                info['artifacts_files'] = os.listdir(self.artifacts_path)
            
            if os.path.exists(self.client_path):
                info['client_files'] = os.listdir(self.client_path)
            
            return jsonify(info)
    
    def initialize(self):
        """Initialize the predictor"""
        print("🚀 Initializing Sindh House Price Predictor...")
        print(f"📁 Current directory: {self.current_dir}")
        print(f"📁 Artifacts path: {self.artifacts_path}")
        print(f"📁 Client path: {self.client_path}")
        
        # Check paths
        if not os.path.exists(self.artifacts_path):
            print(f"❌ Artifacts directory not found: {self.artifacts_path}")
            return False
        
        if not os.path.exists(self.client_path):
            print(f"❌ Client directory not found: {self.client_path}")
            return False
        
        # Load model
        if not self.load_artifacts():
            print("❌ Failed to load model artifacts")
            return False
        
        print("✅ Model artifacts loaded successfully!")
        
        # Test prediction
        print("🧪 Testing prediction...")
        test_pred = self.predict_price(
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
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Run the Flask application"""
        if self.initialize():
            print("\n🌐 Server starting on http://localhost:5000")
            print("📱 Access the application in your browser")
            print("⏹️  Press Ctrl+C to stop the server\n")
            self.app.run(host=host, port=port, debug=debug)
        else:
            print("💥 Server initialization failed!")
            return False

def main():
    """Main function"""
    print("🏠 Sindh House Price Predictor - Complete Application")
    print("=" * 60)
    
    # Create predictor instance
    predictor = HousePricePredictor()
    
    # Open browser after 3 seconds
    def open_browser():
        time.sleep(3)
        print("🌐 Opening browser...")
        webbrowser.open('http://localhost:5000')
    
    browser_thread = threading.Thread(target=open_browser)
    browser_thread.daemon = True
    browser_thread.start()
    
    # Run the application
    try:
        predictor.run()
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()