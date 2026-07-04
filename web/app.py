"""
House Price Prediction - Flask Web Application
================================================
A web-based interface for predicting California house prices
using the trained Linear Regression model.

Usage:
    python web/app.py

Then open http://127.0.0.1:5000 in your browser.

"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ============================================================
# Flask App Configuration
# ============================================================
app = Flask(__name__)

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "house_price_model.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "models", "scaler.pkl")
COLUMNS_PATH = os.path.join(PROJECT_ROOT, "models", "feature_columns.pkl")

OCEAN_CATEGORIES = ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']

# Load model and scaler at startup
model = None
scaler = None
feature_columns = None


def load_model():
    """Load the trained model, scaler, and feature columns."""
    global model, scaler, feature_columns
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        feature_columns = joblib.load(COLUMNS_PATH)
        print("[OK] Model, scaler, and feature columns loaded successfully")
    except FileNotFoundError:
        print("[FAIL] Model files not found. Please train the model first:")
        print("    python src/model.py")
        sys.exit(1)


# ============================================================
# Routes
# ============================================================
@app.route('/')
def home():
    """Render the main prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    try:
        # Get form data
        housing_median_age = int(request.form.get('housing_median_age', 0))
        total_rooms = int(request.form.get('total_rooms', 0))
        total_bedrooms = int(request.form.get('total_bedrooms', 0))
        population = int(request.form.get('population', 0))
        households = int(request.form.get('households', 0))
        median_income = float(request.form.get('median_income', 0))
        ocean_proximity = request.form.get('ocean_proximity', 'INLAND')

        # Validate inputs
        errors = []
        if housing_median_age < 1 or housing_median_age > 52:
            errors.append("Housing median age should be between 1 and 52")
        if total_rooms < 1:
            errors.append("Total rooms must be at least 1")
        if total_bedrooms < 1:
            errors.append("Total bedrooms must be at least 1")
        if population < 1:
            errors.append("Population must be at least 1")
        if households < 1:
            errors.append("Households must be at least 1")
        if median_income <= 0 or median_income > 15:
            errors.append("Median income should be between 0.5 and 15 (in $10,000s)")
        if ocean_proximity not in OCEAN_CATEGORIES:
            errors.append(f"Ocean proximity must be one of: {OCEAN_CATEGORIES}")

        if errors:
            return jsonify({'success': False, 'errors': errors})

        # Build feature DataFrame
        data = {
            'housing_median_age': [housing_median_age],
            'total_rooms': [total_rooms],
            'total_bedrooms': [total_bedrooms],
            'population': [population],
            'households': [households],
            'median_income': [median_income],
        }

        # One-hot encode ocean_proximity
        for cat in OCEAN_CATEGORIES:
            col_name = f'ocean_proximity_{cat}'
            if col_name in feature_columns:
                data[col_name] = [1 if ocean_proximity == cat else 0]

        df = pd.DataFrame(data)

        # Add any missing columns as 0
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0

        df = df[feature_columns]

        # Scale and predict
        features_scaled = scaler.transform(df)
        predicted_price = model.predict(features_scaled)[0]
        predicted_price = max(predicted_price, 0)

        return jsonify({
            'success': True,
            'predicted_price': f"${predicted_price:,.2f}",
            'price_value': round(predicted_price, 2),
            'inputs': {
                'housing_median_age': housing_median_age,
                'total_rooms': total_rooms,
                'total_bedrooms': total_bedrooms,
                'population': population,
                'households': households,
                'median_income': median_income,
                'ocean_proximity': ocean_proximity
            }
        })

    except Exception as e:
        return jsonify({'success': False, 'errors': [str(e)]})


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    load_model()
    print("\n" + "=" * 50)
    print("  House Price Prediction Web App")
    print("  Dataset: California Housing (Kaggle)")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='127.0.0.1', port=5000)
