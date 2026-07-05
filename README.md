# 🏠 Sindh House Price Predictor — ML Powered Real Estate Valuation

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)

> **A Machine Learning web app** that predicts residential property prices across Sindh, Pakistan. Input property details through a clean web interface and get an instant price estimate in Pakistani Rupees (Lakhs), powered by a trained regression model.

**🌐 Live Demo:** [sindh-house-price.vercel.app](https://house-price-prediction-amber-rho.vercel.app/)  
**📁 GitHub Repo:** [github.com/AsgharGhanghro/House-price-prediction-model](https://github.com/AsgharGhanghro/House_Price_Prediction/)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [How It Works](#-how-it-works)
- [API Reference](#-api-reference)
- [Dataset](#-dataset)
- [Troubleshooting](#-troubleshooting)
- [Deployment](#-deployment)
- [Contributing](#-contributing)
- [License](#-license)
- [Author](#-author)

---

## 🌟 Overview

This project connects a **scikit-learn regression model** with a lightweight Flask REST API and a plain HTML/CSS/JS frontend to deliver real-time house price predictions for properties in Sindh, Pakistan.

The ML model is trained and exported inside a Jupyter Notebook using the `Sindh_House_Data.csv` dataset. The trained model and encoders are serialized with `joblib` and loaded at server startup for fast inference.

Perfect for learning how to take a machine learning model from notebook to a fully working web application!

---

## ✨ Features

- 🤖 **ML-Based Prediction** — Trained regression model estimates property prices based on location, area type, square footage, bathrooms, balconies, and BHK
- 🌐 **Web Interface** — Clean, responsive frontend built with HTML, CSS, and JavaScript
- ⚡ **Flask REST API** — Lightweight Python backend with clearly defined endpoints
- 📓 **Jupyter Notebook** — Full data cleaning, feature engineering, and model training pipeline in `House_Price.ipynb`
- 📊 **Rich Dataset** — Trained on real Sindh residential property listings
- 🔄 **Label Encoding** — Handles unseen categorical values gracefully with fallback defaults
- 🚀 **Vercel Deployment** — One-click deployable to the web

---

## 📁 Project Structure

```
House-price-prediction-model/
│
├── client/
│   └── index.html                    # Frontend UI — form, results, API calls
│
├── model/
│   └── Sindh_House_Data.csv          # Raw training dataset
│
├── Server/
│   ├── artifacts/
│   │   ├── model.pkl                 # Trained regression model (joblib)
│   │   ├── label_encoders.pkl        # LabelEncoders for categorical features
│   │   ├── feature_info.pkl          # Feature metadata (names, types, target)
│   │   ├── column_descriptions.json  # Human-readable column metadata
│   │   └── House_Price.ipynb         # ML model development & training notebook
│   │
│   ├── __init__.py                   # Package initializer
│   ├── model_hnadler.py              # Model handler utility class
│   ├── server.py                     # Flask app — routes & prediction logic
│   ├── utils.py                      # Helper utilities
│   └── requirements.txt              # Python dependencies
│
├── app.py                            # Root entry point
├── vercel.json                       # Vercel deployment configuration
├── .gitignore                        # Excludes sensitive & large files from Git
├── install_requirements.bat          # Windows dependency installer
├── run.bat                           # Windows server launcher
├── start_server.bat                  # Alternative Windows launcher
└── setup.sh                         # Unix setup script
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.11 or higher**
- pip (Python package manager)
- Git
- A modern web browser

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/House-price-prediction-model.git
cd House-price-prediction-model
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r Server/requirements.txt
```

Or on Windows, simply run:

```bash
install_requirements.bat
```

### 4. Generate Model Artifacts

Open and run all cells in the training notebook to generate the `.pkl` files:

```bash
jupyter notebook Server/artifacts/House_Price.ipynb
```

> ⚠️ **Important:** The `.pkl` artifacts are excluded from Git. You must run the notebook in your local environment to generate them before starting the server.

### 5. Start the Application

```bash
python app.py
```

Or use the Windows batch script:

```bash
run.bat
```

On a successful start you will see:

```
🚀 Initializing Sindh House Price Predictor Server...
✅ Model artifacts loaded successfully!
✅ Test prediction: ₹XXXX.XX Lakhs
🌐 Server starting on http://localhost:5000
```

Then open your browser at **http://localhost:5000**

### 6. (Optional) Explore the Notebook

```bash
jupyter notebook Server/artifacts/House_Price.ipynb
```

---

## 🧠 How It Works

```
Sindh_House_Data.csv  (Dataset)
          │
          ▼
House_Price.ipynb  (Jupyter Notebook)
  - Load & clean the dataset
  - Handle range values in sqft (e.g. "1200–1500" → averaged)
  - Encode categorical features with LabelEncoder
  - Train regression model
  - Export model.pkl, label_encoders.pkl, feature_info.pkl
          │
          ▼
server.py  (Flask Backend)
  - Loads artifacts at startup
  - Validates & preprocesses incoming requests
  - Runs model.predict() and returns price
          │
          ▼
client/index.html  (Web Frontend)
  - User fills in property details
  - JavaScript POSTs to /predict
  - Predicted price (in Lakhs ₨) displayed on screen
```

### ML Pipeline Steps

1. **Data Loading** — Read `Sindh_House_Data.csv` with pandas
2. **Text Cleaning** — Parse range sqft values, drop nulls
3. **Encoding** — LabelEncode `area_type` and `location` columns
4. **Feature Selection** — `area_type`, `location`, `total_sqft_clean`, `bath`, `balcony`, `bhk`
5. **Model Training** — Regression model fit on processed data
6. **Serialization** — Artifacts saved with `joblib.dump()`
7. **Inference** — Server loads artifacts once, predicts on each request

---

## 📡 API Reference

Base URL (local): `http://localhost:5000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the frontend HTML application |
| `GET` | `/health` | Health check — returns model loaded status |
| `GET` | `/api/locations` | Returns sorted list of all available locations |
| `GET` | `/api/area_types` | Returns sorted list of all area types |
| `GET` | `/api/model_info` | Returns model type, features & importances |
| `POST` | `/predict` | Accepts property details, returns price prediction |

### POST `/predict` — Request Body

```json
{
  "area_type": "Super built-up  Area",
  "location": "Clifton",
  "total_sqft": 1200,
  "bath": 2,
  "balcony": 1,
  "bhk": 2
}
```

### POST `/predict` — Success Response

```json
{
  "success": true,
  "prediction": 8250.75,
  "message": "Price prediction generated successfully"
}
```

### Field Validation Rules

| Field | Type | Rule |
|-------|------|------|
| `area_type` | string | Must match a value from `/api/area_types` |
| `location` | string | Must match a value from `/api/locations` |
| `total_sqft` | float | Must be `> 0` |
| `bath` | integer | Must be `> 0` |
| `balcony` | integer | Must be `>= 0` |
| `bhk` | integer | Must be `> 0` |

---

## 📊 Dataset

The dataset lives in `model/Sindh_House_Data.csv` and contains real residential property listings from Sindh, Pakistan.

| Field | Description |
|-------|-------------|
| `area_type` | Property area classification (Super built-up, Plot Area, etc.) |
| `location` | Neighborhood or area (Clifton, DHA, Gulshan-e-Iqbal, etc.) |
| `total_sqft` | Total carpet area in square feet (may be a range like "1200–1500") |
| `bath` | Number of bathrooms |
| `balcony` | Number of balconies |
| `bhk` | Number of bedrooms |
| `price` | Target — property price in Pakistani Rupees (Lakhs) |

> ⚠️ The dataset is excluded from the Git repository. Place `Sindh_House_Data.csv` in the `model/` folder before running the notebook.

---

## 🔧 Troubleshooting

### ❌ `No module named 'numpy._core'`

Your `.pkl` files were serialized with a **different NumPy version** than your current environment. Fix by pinning to the exact versions used during training:

```bash
pip install numpy==1.24.3 scikit-learn==1.3.0 joblib==1.3.2
```

Then re-run `House_Price.ipynb` to regenerate the artifacts.

### ❌ `Artifacts directory not found`

The `Server/artifacts/` folder must contain `model.pkl`, `label_encoders.pkl`, and `feature_info.pkl`. These are excluded from Git — run the Jupyter notebook to generate them locally.

### ❌ `CORS policy blocked`

Ensure `Flask-CORS` is installed:

```bash
pip install Flask-CORS==4.0.0
```

### ❌ Port 5000 already in use

```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# macOS / Linux
lsof -i :5000
kill -9 <PID>
```

---

## 🌐 Deployment (Vercel)

This project is deployed on **Vercel** using the included `vercel.json` config file.

### Deploy Your Own Copy

1. Fork this repository
2. Go to [vercel.com](https://vercel.com) → **New Project**
3. Import your forked GitHub repo
4. Vercel auto-detects the config and deploys
5. Your app is live! 🎉

### Manual Deploy via CLI

```bash
npm install -g vercel
vercel login
vercel --prod
```

> ⚠️ **Note:** Vercel serverless functions have a 50MB limit. Ensure your `model.pkl` is not excessively large. Consider using a cloud storage bucket (S3, Google Drive) to serve large artifact files at runtime if needed.

---

## 🔮 Future Improvements

- [ ] Map-based location picker
- [ ] Price trend charts by area
- [ ] Confidence interval display for predictions
- [ ] Model comparison dashboard (RF vs XGBoost vs LinearReg)
- [ ] User feedback / correction system to improve model
- [ ] Dark mode toggle
- [ ] Multi-city support (Karachi, Hyderabad, Sukkur)
- [ ] REST API with public endpoints and rate limiting
- [ ] Docker support for containerized deployment

---

## 🤝 Contributing

Contributions are welcome! Here's how:

1. **Fork** the repository
2. Create a feature branch
   ```bash
   git checkout -b feature/YourFeature
   ```
3. Commit your changes
   ```bash
   git commit -m "feat: add YourFeature"
   ```
4. Push to your branch
   ```bash
   git push origin feature/YourFeature
   ```
5. Open a **Pull Request**

---

## 📄 License

MIT License — Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.

---

## 👤 Author

**Your Name**

- 🐙 GitHub: [AsgharGhanghro](https://github.com/AsgharGhanghro/)
- 📧 Email: aliasghargh540@gmail.com
- 🔗 Project: [github.com/your-username/House-price-prediction-model](https://github.com/AsgharGhanghro/House_Price_Prediction/)

---

## 🙏 Acknowledgments

- Open-source ML and data science community
- Sindh real estate dataset contributors
- scikit-learn and Flask teams
- Vercel for free hosting

---

⭐ **If this project helped you, give it a star!**

---

*Made with Python, Machine Learning, and chai ☕*
