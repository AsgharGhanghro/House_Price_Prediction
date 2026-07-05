# generate_artifacts.py
import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

def generate_missing_artifacts():
    """Generate missing model artifacts"""
    
    print("🚀 Generating missing artifacts...")
    
    artifacts_path = os.path.join(os.path.dirname(__file__), 'artifacts')
    
    # Check if files already exist
    model_path = os.path.join(artifacts_path, 'model.pkl')
    encoders_path = os.path.join(artifacts_path, 'label_encoders.pkl')
    feature_info_path = os.path.join(artifacts_path, 'feature_info.pkl')
    
    if all(os.path.exists(p) for p in [model_path, encoders_path, feature_info_path]):
        print("✅ All artifact files already exist!")
        return True
    
    print("📁 Generating new model artifacts...")
    
    # Create sample data for Sindh housing market
    np.random.seed(42)
    
    locations = ['Clifton', 'Defence', 'Gulshan', 'Korangi', 'Saddar', 
                 'Peoples Colony', 'Model Colony', 'Gulistan-e-Johar', 
                 'North Nazimabad', 'Liaquatabad', 'Nazimabad', 'Gulberg',
                 'Shah Faisal Colony', 'Malir', 'Landhi', 'Korangi Industrial']
    
    area_types = ['Super built-up  Area', 'Built-up  Area', 'Plot  Area', 'Carpet  Area']
    
    # Generate synthetic data
    n_samples = 1000
    df = pd.DataFrame({
        'area_type': np.random.choice(area_types, n_samples),
        'location': np.random.choice(locations, n_samples),
        'total_sqft': np.random.uniform(400, 6000, n_samples),
        'bath': np.random.randint(1, 6, n_samples),
        'balcony': np.random.randint(0, 4, n_samples),
        'bhk': np.random.randint(1, 7, n_samples),
    })
    
    # Calculate realistic prices
    location_base_price = {
        'Clifton': 180, 'Defence': 160, 'Gulshan': 90, 'Korangi': 60,
        'Saddar': 70, 'Peoples Colony': 75, 'Model Colony': 55,
        'Gulistan-e-Johar': 80, 'North Nazimabad': 70, 'Liaquatabad': 65,
        'Nazimabad': 68, 'Gulberg': 78, 'Shah Faisal Colony': 58,
        'Malir': 50, 'Landhi': 42, 'Korangi Industrial': 45
    }
    
    area_type_multiplier = {
        'Super built-up  Area': 1.1,
        'Built-up  Area': 1.0,
        'Plot  Area': 0.9,
        'Carpet  Area': 1.2
    }
    
    def calculate_price(row):
        base = location_base_price.get(row['location'], 100)
        area_mult = area_type_multiplier.get(row['area_type'], 1.0)
        bhk_factor = 1 + (row['bhk'] - 1) * 0.08
        bath_factor = 1 + (row['bath'] - 1) * 0.03
        balcony_bonus = row['balcony'] * 3
        
        price = (base * row['total_sqft'] * area_mult * bhk_factor * bath_factor) / 100000
        price = price + balcony_bonus
        
        # Add realistic noise
        noise = np.random.uniform(0.85, 1.15)
        price = price * noise
        
        return max(price, 15)
    
    df['price_lakhs'] = df.apply(calculate_price, axis=1)
    
    print(f"✅ Generated {len(df)} samples")
    print(f"💰 Price range: {df['price_lakhs'].min():.2f} - {df['price_lakhs'].max():.2f} Lakhs")
    
    # Prepare features
    features = ['area_type', 'location', 'total_sqft', 'bath', 'balcony', 'bhk']
    target = 'price_lakhs'
    
    X = df[features].copy()
    y = df[target]
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['area_type', 'location']
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        print(f"✅ Encoded {col}: {len(le.classes_)} unique values")
    
    # Train model
    print("🧠 Training model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    from sklearn.metrics import r2_score, mean_absolute_error
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"📊 Model Performance:")
    print(f"  • R² Score: {r2:.4f}")
    print(f"  • MAE: {mae:.2f} Lakhs")
    
    # Create artifacts directory if it doesn't exist
    os.makedirs(artifacts_path, exist_ok=True)
    
    # Save artifacts
    joblib.dump(model, model_path)
    print(f"✅ Model saved to: {model_path}")
    
    joblib.dump(label_encoders, encoders_path)
    print(f"✅ Encoders saved to: {encoders_path}")
    
    feature_info = {
        'features': features,
        'categorical_features': categorical_cols,
        'target': target,
        'model_type': type(model).__name__,
        'performance': {
            'r2_score': float(r2),
            'mean_absolute_error': float(mae)
        }
    }
    
    joblib.dump(feature_info, feature_info_path)
    print(f"✅ Feature info saved to: {feature_info_path}")
    
    # Also save as JSON for easy viewing
    with open(os.path.join(artifacts_path, 'feature_info.json'), 'w') as f:
        json.dump(feature_info, f, indent=2)
    
    print("\n🎉 Artifacts generated successfully!")
    print(f"📁 Location: {artifacts_path}")
    print(f"📄 Files created: model.pkl, label_encoders.pkl, feature_info.pkl")
    
    return True

if __name__ == "__main__":
    generate_missing_artifacts()