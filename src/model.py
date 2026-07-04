"""
House Price Prediction - Model Training & Evaluation
=====================================================
Trains a Linear Regression model on the California Housing dataset
from Kaggle, evaluates its performance, generates visualizations,
and saves the trained model for later use.

Dataset: California Housing Prices (Kaggle)
Features used:
  - housing_median_age: Median age of houses in a block
  - total_rooms: Total number of rooms in a block
  - total_bedrooms: Total number of bedrooms in a block
  - population: Block population
  - households: Number of households in a block
  - median_income: Median income of households (in tens of thousands USD)
  - ocean_proximity: Proximity to the ocean (categorical, one-hot encoded)

Target: median_house_value

"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import joblib


# ============================================================
# Configuration
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "housing.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "house_price_model.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "models", "scaler.pkl")
COLUMNS_PATH = os.path.join(PROJECT_ROOT, "models", "feature_columns.pkl")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

# Numerical features for the model
NUMERICAL_FEATURES = [
    'housing_median_age', 'total_rooms', 'total_bedrooms',
    'population', 'households', 'median_income'
]

# Categorical feature (will be one-hot encoded)
CATEGORICAL_FEATURE = 'ocean_proximity'

TARGET_COLUMN = 'median_house_value'
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ============================================================
# Data Loading
# ============================================================
def load_data(filepath=DATA_PATH):
    """
    Load the California Housing dataset from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        The loaded dataset.
    """
    df = pd.read_csv(filepath)
    print(f"[OK] Data loaded: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"     Source: Kaggle - California Housing Prices")
    return df


# ============================================================
# Data Cleaning
# ============================================================
def clean_data(df):
    """
    Clean the dataset: handle missing values and remove outliers.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset.
    """
    print(f"\n[>>] Cleaning data...")
    initial_rows = len(df)

    # Check for missing values
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        print(f"     Missing values found:")
        for col, count in missing_cols.items():
            print(f"       {col}: {count} ({count/len(df)*100:.1f}%)")

        # Fill missing total_bedrooms with median
        df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].median())
        print(f"     Filled missing values with median")

    # Drop longitude and latitude (not used as direct features)
    if 'longitude' in df.columns and 'latitude' in df.columns:
        df = df.drop(columns=['longitude', 'latitude'])
        print(f"     Dropped longitude/latitude columns (using ocean_proximity for location)")

    # Remove extreme outliers in target (capped values at 500001)
    capped_count = (df[TARGET_COLUMN] >= 500001).sum()
    if capped_count > 0:
        df = df[df[TARGET_COLUMN] < 500001]
        print(f"     Removed {capped_count} capped price entries (>= $500,001)")

    final_rows = len(df)
    print(f"[OK] Data cleaned: {initial_rows} -> {final_rows} rows ({initial_rows - final_rows} removed)")

    return df


# ============================================================
# Exploratory Data Analysis
# ============================================================
def perform_eda(df):
    """
    Perform Exploratory Data Analysis and save visualizations.

    Parameters
    ----------
    df : pd.DataFrame
        The cleaned dataset.
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Set plot style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12

    # Get only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])

    # --- 1. Correlation Heatmap ---
    print("[>>] Generating correlation heatmap...")
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation_matrix = numeric_df.corr()
    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt='.3f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax
    )
    ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'correlation_heatmap.png'), dpi=150)
    plt.close(fig)
    print(f"    Saved: plots/correlation_heatmap.png")

    # --- 2. Feature Distribution Plots ---
    print("[>>] Generating feature distribution plots...")
    num_cols = list(numeric_df.columns)
    n_features = len(num_cols)
    n_rows = (n_features + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(16, 4 * n_rows))
    axes = axes.flatten()
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6',
              '#1abc9c', '#e67e22', '#34495e']

    for idx, col in enumerate(num_cols):
        axes[idx].hist(df[col], bins=40, color=colors[idx % len(colors)],
                        edgecolor='white', alpha=0.8)
        axes[idx].set_title(f'Distribution of {col}', fontweight='bold', fontsize=10)
        axes[idx].set_xlabel(col, fontsize=9)
        axes[idx].set_ylabel('Frequency', fontsize=9)

    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Feature Distributions (California Housing)', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'feature_distributions.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: plots/feature_distributions.png")

    # --- 3. Scatter plots: key features vs price ---
    print("[>>] Generating scatter plots...")
    key_features = ['median_income', 'housing_median_age', 'total_rooms', 'households']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors_scatter = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    for idx, col in enumerate(key_features):
        row, column = divmod(idx, 2)
        axes[row, column].scatter(df[col], df[TARGET_COLUMN],
                                   alpha=0.2, color=colors_scatter[idx], s=10)
        axes[row, column].set_title(f'{col} vs Price', fontweight='bold', fontsize=13)
        axes[row, column].set_xlabel(col, fontsize=11)
        axes[row, column].set_ylabel('Median House Value ($)', fontsize=11)
        axes[row, column].grid(True, alpha=0.3)

    plt.suptitle('Key Features vs House Price', fontsize=18, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'feature_vs_price.png'), dpi=150)
    plt.close(fig)
    print(f"    Saved: plots/feature_vs_price.png")

    # --- 4. Ocean Proximity distribution ---
    print("[>>] Generating ocean proximity plot...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Count plot
    ocean_counts = df[CATEGORICAL_FEATURE].value_counts()
    axes[0].barh(ocean_counts.index, ocean_counts.values, color=colors_scatter)
    axes[0].set_xlabel('Count', fontsize=12)
    axes[0].set_title('Distribution of Ocean Proximity', fontweight='bold', fontsize=13)

    # Box plot of price by ocean proximity
    ocean_categories = df[CATEGORICAL_FEATURE].unique()
    box_data = [df[df[CATEGORICAL_FEATURE] == cat][TARGET_COLUMN] for cat in ocean_categories]
    axes[1].boxplot(box_data, labels=ocean_categories, vert=True)
    axes[1].set_ylabel('Median House Value ($)', fontsize=12)
    axes[1].set_title('House Value by Ocean Proximity', fontweight='bold', fontsize=13)
    axes[1].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'ocean_proximity_analysis.png'), dpi=150)
    plt.close(fig)
    print(f"    Saved: plots/ocean_proximity_analysis.png")

    print("[OK] EDA complete!")


# ============================================================
# Data Preprocessing
# ============================================================
def preprocess_data(df):
    """
    Prepare data for modeling: encode categoricals, split, and scale.

    Parameters
    ----------
    df : pd.DataFrame
        The cleaned dataset.

    Returns
    -------
    tuple
        (X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_columns)
    """
    # One-hot encode ocean_proximity
    df_encoded = pd.get_dummies(df, columns=[CATEGORICAL_FEATURE], drop_first=True)

    # Separate features and target
    feature_columns = [col for col in df_encoded.columns if col != TARGET_COLUMN]
    X = df_encoded[feature_columns]
    y = df_encoded[TARGET_COLUMN]

    print(f"[OK] Features prepared: {len(feature_columns)} features (after one-hot encoding)")
    print(f"     Features: {feature_columns}")

    # Split into training and testing sets (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"[OK] Data split: Train={X_train.shape[0]}, Test={X_test.shape[0]}")

    # Feature scaling using StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"[OK] Features scaled using StandardScaler")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_columns


# ============================================================
# Model Training
# ============================================================
def train_model(X_train, y_train):
    """
    Train a Linear Regression model.

    Parameters
    ----------
    X_train : np.ndarray
        Scaled training features.
    y_train : pd.Series
        Training target values.

    Returns
    -------
    LinearRegression
        The trained model.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    print(f"[OK] Linear Regression model trained successfully")
    return model


# ============================================================
# Model Evaluation
# ============================================================
def evaluate_model(model, X_test, y_test, feature_columns):
    """
    Evaluate the trained model and generate evaluation plots.

    Parameters
    ----------
    model : LinearRegression
        The trained model.
    X_test : np.ndarray
        Scaled test features.
    y_test : pd.Series
        True test target values.
    feature_columns : list
        List of feature column names.

    Returns
    -------
    dict
        Dictionary of evaluation metrics.
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    metrics = {
        'R2 Score': r2,
        'Mean Absolute Error (MAE)': mae,
        'Mean Squared Error (MSE)': mse,
        'Root Mean Squared Error (RMSE)': rmse
    }

    # Print metrics
    print("\n" + "=" * 50)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 50)
    for name, value in metrics.items():
        if name == 'R2 Score':
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: ${value:,.2f}")
    print("=" * 50)

    # --- 1. Actual vs Predicted Plot ---
    print("\n[>>] Generating Actual vs Predicted plot...")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.3, color='#3498db', s=10,
               edgecolor='white', linewidth=0.3)

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
            label='Perfect Prediction')

    ax.set_xlabel('Actual Price ($)', fontsize=14)
    ax.set_ylabel('Predicted Price ($)', fontsize=14)
    ax.set_title(f'Actual vs Predicted House Prices\n(R2 = {r2:.4f})',
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'actual_vs_predicted.png'), dpi=150)
    plt.close(fig)
    print(f"    Saved: plots/actual_vs_predicted.png")

    # --- 2. Residuals Plot ---
    print("[>>] Generating Residuals plot...")
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Residual scatter
    axes[0].scatter(y_pred, residuals, alpha=0.3, color='#e74c3c', s=10)
    axes[0].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0].set_xlabel('Predicted Price ($)', fontsize=12)
    axes[0].set_ylabel('Residual ($)', fontsize=12)
    axes[0].set_title('Residuals vs Predicted', fontweight='bold', fontsize=14)
    axes[0].grid(True, alpha=0.3)

    # Residual histogram
    axes[1].hist(residuals, bins=50, color='#2ecc71', edgecolor='white', alpha=0.8)
    axes[1].set_xlabel('Residual ($)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Residual Distribution', fontweight='bold', fontsize=14)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Residual Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'residual_analysis.png'), dpi=150)
    plt.close(fig)
    print(f"    Saved: plots/residual_analysis.png")

    # --- 3. Feature Importance (Coefficients) ---
    print("[>>] Generating Feature Importance plot...")
    coefficients = model.coef_
    fig, ax = plt.subplots(figsize=(10, 6))

    # Sort by absolute value
    sorted_idx = np.argsort(np.abs(coefficients))
    sorted_features = [feature_columns[i] for i in sorted_idx]
    sorted_coefs = coefficients[sorted_idx]

    colors_bar = ['#e74c3c' if c < 0 else '#2ecc71' for c in sorted_coefs]
    bars = ax.barh(sorted_features, sorted_coefs, color=colors_bar,
                   edgecolor='white', height=0.6)

    ax.set_xlabel('Coefficient Value (Scaled)', fontsize=13)
    ax.set_title('Feature Importance\n(Linear Regression Coefficients)',
                 fontsize=16, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    ax.axvline(x=0, color='black', linewidth=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'feature_importance.png'), dpi=150)
    plt.close(fig)
    print(f"    Saved: plots/feature_importance.png")

    print("[OK] Evaluation complete!")
    return metrics


# ============================================================
# Save Model
# ============================================================
def save_model(model, scaler, feature_columns,
               model_path=MODEL_PATH, scaler_path=SCALER_PATH,
               columns_path=COLUMNS_PATH):
    """
    Save the trained model, scaler, and feature columns to disk.

    Parameters
    ----------
    model : LinearRegression
        The trained model.
    scaler : StandardScaler
        The fitted scaler.
    feature_columns : list
        List of feature column names.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(feature_columns, columns_path)
    print(f"[OK] Model saved to: {model_path}")
    print(f"[OK] Scaler saved to: {scaler_path}")
    print(f"[OK] Feature columns saved to: {columns_path}")


# ============================================================
# Main Pipeline
# ============================================================
def main():
    """Run the complete model training pipeline."""
    print("=" * 60)
    print("  House Price Prediction - Model Training Pipeline")
    print("  Dataset: California Housing Prices (Kaggle)")
    print("=" * 60)

    # Step 1: Load data
    print("\n--- Step 1: Loading Data ---")
    df = load_data()
    print(df.head().to_string())

    # Step 2: Clean data
    print("\n--- Step 2: Data Cleaning ---")
    df = clean_data(df)

    # Step 3: EDA
    print("\n--- Step 3: Exploratory Data Analysis ---")
    perform_eda(df)

    # Step 4: Preprocess
    print("\n--- Step 4: Data Preprocessing ---")
    X_train, X_test, y_train, y_test, scaler, feature_columns = preprocess_data(df)

    # Step 5: Train
    print("\n--- Step 5: Model Training ---")
    model = train_model(X_train, y_train)

    # Step 6: Evaluate
    print("\n--- Step 6: Model Evaluation ---")
    metrics = evaluate_model(model, X_test, y_test, feature_columns)

    # Step 7: Save
    print("\n--- Step 7: Saving Model ---")
    save_model(model, scaler, feature_columns)

    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print("=" * 60)

    return model, scaler, metrics


if __name__ == "__main__":
    main()
