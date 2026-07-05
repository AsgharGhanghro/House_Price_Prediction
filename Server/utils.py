# def load_artifacts():
#     """Load model artifacts if not already loaded"""
#     global model, label_encoders, feature_info
    
#     if model is None:
#         try:
#             artifacts_path = get_artifacts_path() # type: ignore
            
#             model_path = os.path.join(artifacts_path, 'model.pkl') # type: ignore
#             encoders_path = os.path.join(artifacts_path, 'label_encoders.pkl') # type: ignore
#             feature_info_path = os.path.join(artifacts_path, 'feature_info.pkl') # type: ignore
            
#             # Check if files exist
#             if not all(os.path.exists(path) for path in [model_path, encoders_path, feature_info_path]): # type: ignore
#                 print(f"❌ Missing artifact files in: {artifacts_path}")
#                 return False
            
#             # Suppress the version warning
#             import warnings
#             with warnings.catch_warnings():
#                 warnings.filterwarnings("ignore", category=UserWarning)
                
#                 model = joblib.load(model_path) # type: ignore
#                 label_encoders = joblib.load(encoders_path) # type: ignore
#                 feature_info = joblib.load(feature_info_path) # type: ignore
            
#             print(f"✅ Model artifacts loaded from {artifacts_path}")
#             return True
            
#         except Exception as e:
#             print(f"❌ Error loading model artifacts: {e}")
#             return False
#     return True