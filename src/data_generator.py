"""
House Price Prediction - Data Loader
=====================================
Loads and displays information about the California Housing dataset
from Kaggle. This script can be used to verify the dataset is
properly placed.


Dataset source: https://www.kaggle.com/datasets/camnugent/california-housing-prices


"""

import os
import pandas as pd


def load_and_display_data():
    """Load the Kaggle dataset and display summary information."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, "data", "housing.csv")

    if not os.path.exists(data_path):
        print(f"[FAIL] Dataset not found at: {data_path}")
        print("Please download the California Housing dataset from Kaggle")
        print("and place it at: data/housing.csv")
        return None

    print("=" * 60)
    print("  California Housing Dataset - Data Loader")
    print("  Source: Kaggle")
    print("=" * 60)

    df = pd.read_csv(data_path)

    print(f"\n[OK] Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")

    print("\n--- Sample Data (First 5 Rows) ---")
    print(df.head().to_string(index=False))

    print("\n--- Dataset Statistics ---")
    print(df.describe().to_string())

    print("\n--- Data Types ---")
    print(df.dtypes.to_string())

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        for col, count in missing.items():
            print(f"  {col}: {count} ({count/len(df)*100:.1f}%)")
    else:
        print("  No missing values")

    print("\n--- Ocean Proximity Distribution ---")
    print(df['ocean_proximity'].value_counts().to_string())

    print(f"\n[OK] Data inspection complete!")
    return df


if __name__ == "__main__":
    load_and_display_data()
