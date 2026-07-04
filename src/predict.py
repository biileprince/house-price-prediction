"""
House Price Prediction - CLI Prediction Tool
=============================================
Load the trained model and scaler, then predict house prices
based on user-provided feature values from the California Housing dataset.

Usage:
    python src/predict.py --age 30 --rooms 2000 --bedrooms 400 --population 800 --households 350 --income 4.5 --ocean "NEAR BAY"

"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib


# ============================================================
# Configuration
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "house_price_model.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "models", "scaler.pkl")
COLUMNS_PATH = os.path.join(PROJECT_ROOT, "models", "feature_columns.pkl")

OCEAN_CATEGORIES = ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']


def load_model_and_scaler():
    """
    Load the trained model, scaler, and feature columns from disk.

    Returns
    -------
    tuple
        (model, scaler, feature_columns)

    Raises
    ------
    FileNotFoundError
        If the model or scaler files are not found.
    """
    for path, name in [(MODEL_PATH, "Model"), (SCALER_PATH, "Scaler"),
                       (COLUMNS_PATH, "Feature columns")]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} not found at: {path}\n"
                "Please train the model first by running: python src/model.py"
            )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(COLUMNS_PATH)
    return model, scaler, feature_columns


def predict_price(model, scaler, feature_columns,
                  housing_median_age, total_rooms, total_bedrooms,
                  population, households, median_income, ocean_proximity):
    """
    Predict the price of a house based on its features.

    Parameters
    ----------
    model : LinearRegression
        The trained regression model.
    scaler : StandardScaler
        The fitted feature scaler.
    feature_columns : list
        List of expected feature column names.
    housing_median_age : int
        Median age of houses in the block.
    total_rooms : int
        Total rooms in the block.
    total_bedrooms : int
        Total bedrooms in the block.
    population : int
        Block population.
    households : int
        Number of households.
    median_income : float
        Median income (in tens of thousands USD).
    ocean_proximity : str
        Ocean proximity category.

    Returns
    -------
    float
        Predicted house price.
    """
    # Build a DataFrame row with all features
    data = {
        'housing_median_age': [housing_median_age],
        'total_rooms': [total_rooms],
        'total_bedrooms': [total_bedrooms],
        'population': [population],
        'households': [households],
        'median_income': [median_income],
    }

    # One-hot encode ocean_proximity (matching training columns)
    for cat in OCEAN_CATEGORIES:
        col_name = f'ocean_proximity_{cat}'
        if col_name in feature_columns:
            data[col_name] = [1 if ocean_proximity == cat else 0]

    # Create DataFrame and ensure column order matches training
    df = pd.DataFrame(data)

    # Add any missing columns as 0
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    # Reorder to match training
    df = df[feature_columns]

    # Scale and predict
    features_scaled = scaler.transform(df)
    predicted_price = model.predict(features_scaled)[0]

    return max(predicted_price, 0)  # Ensure non-negative


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="House Price Prediction - Predict California house prices using Linear Regression.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/predict.py --age 30 --rooms 2000 --bedrooms 400 --population 800 --households 350 --income 4.5 --ocean "NEAR BAY"
  python src/predict.py --age 15 --rooms 5000 --bedrooms 1000 --population 2000 --households 800 --income 8.0 --ocean "<1H OCEAN"
  python src/predict.py --age 45 --rooms 1200 --bedrooms 250 --population 500 --households 200 --income 3.0 --ocean "INLAND"
        """
    )

    parser.add_argument(
        '--age', type=int, required=True,
        help='Median age of houses in the block (1-52)'
    )
    parser.add_argument(
        '--rooms', type=int, required=True,
        help='Total rooms in the block (e.g., 2000)'
    )
    parser.add_argument(
        '--bedrooms', type=int, required=True,
        help='Total bedrooms in the block (e.g., 400)'
    )
    parser.add_argument(
        '--population', type=int, required=True,
        help='Block population (e.g., 800)'
    )
    parser.add_argument(
        '--households', type=int, required=True,
        help='Number of households (e.g., 350)'
    )
    parser.add_argument(
        '--income', type=float, required=True,
        help='Median income in tens of thousands USD (e.g., 4.5)'
    )
    parser.add_argument(
        '--ocean', type=str, required=True,
        choices=OCEAN_CATEGORIES,
        help='Ocean proximity: <1H OCEAN, INLAND, ISLAND, NEAR BAY, NEAR OCEAN'
    )

    args = parser.parse_args()

    # Load model
    print("\n" + "=" * 50)
    print("  House Price Prediction System")
    print("  Dataset: California Housing (Kaggle)")
    print("=" * 50)

    try:
        model, scaler, feature_columns = load_model_and_scaler()
        print("[OK] Model loaded successfully")
    except FileNotFoundError as e:
        print(f"[FAIL] Error: {e}")
        return

    # Display input features
    print(f"\n  Input Features:")
    print(f"  |-- Median Age:      {args.age} years")
    print(f"  |-- Total Rooms:     {args.rooms:,}")
    print(f"  |-- Total Bedrooms:  {args.bedrooms:,}")
    print(f"  |-- Population:      {args.population:,}")
    print(f"  |-- Households:      {args.households:,}")
    print(f"  |-- Median Income:   ${args.income * 10000:,.0f}")
    print(f"  +-- Ocean Proximity: {args.ocean}")

    # Predict
    predicted_price = predict_price(
        model, scaler, feature_columns,
        args.age, args.rooms, args.bedrooms,
        args.population, args.households, args.income, args.ocean
    )

    # Display result
    print(f"\n  +==========================================+")
    print(f"  |  Predicted Price: ${predicted_price:>17,.2f}  |")
    print(f"  +==========================================+")
    print()


if __name__ == "__main__":
    main()
