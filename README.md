# House Price Prediction System

**Course:** INF402 - Introduction to Intelligent Systems  
**University:** University of Cape Coast  
**Department:** Computer Science and Information Technology  
**Semester:** II

---

## Project Objective

Build a regression model that predicts house prices based on features such as size, number of rooms, location, age, population, and income.

## Problem Statement

Real estate agencies need systems that estimate property prices accurately for buyers and sellers. This project develops a **Linear Regression** model to predict median house values in California using a real-world Kaggle dataset.

---

## Dataset

**Source:** [California Housing Prices - Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices)

| Feature | Type | Description |
|---------|------|-------------|
| `housing_median_age` | int | Median age of houses in a block |
| `total_rooms` | int | Total number of rooms in a block |
| `total_bedrooms` | float | Total bedrooms in a block (some missing values) |
| `population` | int | Block population |
| `households` | int | Number of households in a block |
| `median_income` | float | Median income (in tens of thousands USD) |
| `ocean_proximity` | str | Proximity to the ocean (categorical) |
| `median_house_value` | int | **Target** - median house value in USD |

**Size:** 20,640 rows x 10 columns

---

## Project Structure

```
house-price-prediction/
├── data/
│   └── housing.csv                     # Kaggle dataset
├── notebooks/
│   └── house_price_prediction.ipynb    # Full analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_generator.py              # Data loader and inspector
│   ├── model.py                       # Model training & evaluation
│   └── predict.py                     # CLI prediction tool
├── web/
│   ├── app.py                         # Flask web application
│   ├── templates/
│   │   └── index.html                 # Web UI
│   └── static/
│       └── style.css                  # Styling
├── models/
│   ├── house_price_model.pkl          # Trained model
│   ├── scaler.pkl                     # Feature scaler
│   └── feature_columns.pkl           # Feature column names
├── plots/                             # Saved visualizations
├── requirements.txt
└── README.md
```

---

## Technologies Used

- **Python** - Programming Language
- **Pandas** - Data Manipulation and Analysis
- **NumPy** - Numerical Computing
- **Scikit-Learn** - Machine Learning (Linear Regression, StandardScaler)
- **Matplotlib** - Data Visualization
- **Seaborn** - Statistical Visualization
- **Flask** - Web Application Framework
- **Joblib** - Model Serialization

---

## Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### 1. Clone/Download the Project

```bash
cd house-price-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Model

```bash
python src/model.py
```

This will:
- Load the Kaggle dataset
- Clean data (handle missing values, remove outliers)
- Perform Exploratory Data Analysis (EDA)
- One-hot encode the `ocean_proximity` categorical feature
- Train the Linear Regression model
- Evaluate the model (R2, MAE, MSE, RMSE)
- Save the trained model, scaler, and feature columns
- Generate visualization plots in the `plots/` directory

---

## Usage

### Option 1: Jupyter Notebook (Recommended for Analysis)

```bash
jupyter notebook notebooks/house_price_prediction.ipynb
```

Or open in **Google Colab** by uploading the notebook.

### Option 2: Command Line Prediction

```bash
python src/predict.py --age 30 --rooms 2000 --bedrooms 400 --population 800 --households 350 --income 4.5 --ocean "NEAR BAY"
```

**Arguments:**
| Argument | Description | Example |
|----------|-------------|---------|
| `--age` | Housing median age (1-52) | 30 |
| `--rooms` | Total rooms in block | 2000 |
| `--bedrooms` | Total bedrooms in block | 400 |
| `--population` | Block population | 800 |
| `--households` | Number of households | 350 |
| `--income` | Median income (x $10,000) | 4.5 |
| `--ocean` | Ocean proximity | "NEAR BAY" |

**Ocean proximity options:** `<1H OCEAN`, `INLAND`, `ISLAND`, `NEAR BAY`, `NEAR OCEAN`

### Option 3: Web Application

```bash
python web/app.py
```

Open your browser and navigate to: **http://127.0.0.1:5000**

---

## Model Performance

The Linear Regression model is evaluated using:

| Metric | Description |
|--------|-------------|
| **R2 Score** | Proportion of variance explained (closer to 1.0 = better) |
| **MAE** | Mean Absolute Error - average prediction error |
| **MSE** | Mean Squared Error - penalizes larger errors |
| **RMSE** | Root Mean Squared Error - interpretable in same units as price |

---

## Methodology

1. **Data Loading:** Real-world California Housing dataset from Kaggle (20,640 records)
2. **Data Cleaning:** Handle 207 missing `total_bedrooms` values (median imputation), remove capped prices
3. **Exploratory Data Analysis:** Correlation analysis, distributions, scatter plots, ocean proximity analysis
4. **Feature Engineering:** One-hot encoding of `ocean_proximity` categorical feature
5. **Preprocessing:** 80/20 train-test split, StandardScaler feature normalization
6. **Model Training:** Scikit-Learn LinearRegression
7. **Evaluation:** R2, MAE, MSE, RMSE metrics with visualization
8. **Deployment:** Flask web application with interactive prediction form

---

## References

1. Ramesh Sharda, Dursun Delen, Efraim Turban (2020). *Analytics, Data Science, & Artificial Intelligence: Systems for Decision Support*, 11th edition. Pearson
2. Stuart Russell and Peter Norvig (2022). *Artificial Intelligence: A Modern Approach*, 3rd Edition, Prentice-Hall
3. Scikit-Learn Documentation: https://scikit-learn.org/stable/
4. California Housing Dataset: https://www.kaggle.com/datasets/camnugent/california-housing-prices

