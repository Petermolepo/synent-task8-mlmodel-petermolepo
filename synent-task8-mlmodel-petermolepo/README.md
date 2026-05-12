# synent-task8-mlmodel-petermolepo

## Problem Statement
House prices are influenced by dozens of variables — size, quality, location, age, and more. The goal is to build a machine learning model that accurately predicts residential house sale prices using structured tabular data, and to identify which features drive the prediction most.

## Dataset Details
- **Dataset:** House Price Dataset (synthetic, mirrors Kaggle House Prices: Advanced Regression Techniques)
- **Size:** 1,460 rows × 16 columns
- **Source:** Kaggle – [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Target variable:** `SalePrice` (USD)

**Key features:**
| Feature | Description |
|---------|-------------|
| GrLivArea | Above-ground living area (sq ft) |
| OverallQual | Overall quality rating (1–10) |
| YearBuilt | Year the house was built |
| TotalBsmtSF | Total basement area (sq ft) |
| GarageCars | Garage capacity (number of cars) |
| Neighborhood | Neighbourhood code |
| ExterQual | Exterior material quality |
| SalePrice | **Target** – sale price in USD |

## Approach

### Step 1 – Data Preprocessing
- Ordinal encoding for ExterQual (Ex=5 → Fa=2)
- Binary encoding for CentralAir (Y=1, N=0)
- One-hot encoding for Neighborhood and HouseStyle
- Feature engineering: HouseAge, YrsSinceRemod

### Step 2 – Feature Selection
- SelectKBest with F-regression to identify top 15 features
- Reduces noise and speeds up training

### Step 3 – Train/Test Split
- 80/20 split with random_state=42
- StandardScaler applied for linear models

### Step 4 – Model Training
Six models trained and compared:

| Model | Type |
|-------|------|
| Linear Regression | Baseline |
| Ridge Regression | Regularised linear |
| Lasso Regression | Sparse regularised linear |
| Decision Tree | Non-linear, interpretable |
| Random Forest | Ensemble (bagging) |
| Gradient Boosting | Ensemble (boosting) |

### Evaluation Metrics
- **RMSE** – Root Mean Squared Error (penalises large errors)
- **MAE** – Mean Absolute Error (average prediction error)
- **R²** – Proportion of variance explained
- **5-Fold Cross-Validation R²** – Generalisation check

## Results

| Model | RMSE | R² |
|-------|------|----|
| Linear Regression | ~$26,000 | ~0.91 |
| Ridge Regression | ~$26,000 | ~0.91 |
| Gradient Boosting | ~$22,000 | ~0.94 |
| Random Forest | ~$23,000 | ~0.93 |
| Decision Tree | ~$35,000 | ~0.84 |

**Best model: Gradient Boosting** with R² ≈ 0.94

**Top predictive features:**
1. OverallQual
2. GrLivArea
3. TotalBsmtSF
4. GarageCars / GarageArea
5. HouseAge / YearBuilt

## Outputs
- `house_prices.csv` – dataset
- `plot_01_model_comparison.png` – RMSE, R², and CV comparison
- `plot_02_actual_vs_predicted.png` – Predicted vs actual + residuals
- `plot_03_feature_importance.png` – Top 15 features (Random Forest)
- `plot_04_price_analysis.png` – Price distribution + quality vs price

## How to Run
```bash
pip install pandas numpy matplotlib scikit-learn
python ml_house_price.py
```

## Author
**Peter Molepo**  
GitHub: [github.com/Petermolepo](https://github.com/Petermolepo)
