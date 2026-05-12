"""
Synent Technologies – Data Science Internship
Task 8: Machine Learning Model
Dataset: House Price Dataset
Author: Peter Molepo
Objective: Build a prediction model for house prices with full ML pipeline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.size": 11,
    "axes.titleweight": "bold",
})


# ─────────────────────────────────────────────────────────
#  1. GENERATE HOUSE PRICE DATASET
# ─────────────────────────────────────────────────────────

def create_house_dataset():
    """
    Realistic house price dataset with 15 features.
    Inspired by the Ames Housing / Kaggle House Prices dataset structure.
    """
    np.random.seed(42)
    n = 1460  # matches real Kaggle dataset

    # Core features
    gr_liv_area    = np.random.normal(1500, 500, n).clip(400, 4000).round(0)
    overall_qual   = np.random.choice(range(1, 11), n,
                                       p=[0.01, 0.02, 0.05, 0.07, 0.15, 0.20,
                                          0.20, 0.15, 0.10, 0.05])
    year_built     = np.random.randint(1880, 2011, n)
    year_remod     = np.array([max(yb, np.random.randint(yb, 2011))
                                for yb in year_built])
    total_bsmt_sf  = np.random.normal(1000, 400, n).clip(0, 3000).round(0)
    garage_cars    = np.random.choice([0, 1, 2, 3, 4], n, p=[0.05, 0.10, 0.60, 0.22, 0.03])
    garage_area    = garage_cars * np.random.normal(250, 50, n).clip(100, 400)
    full_bath      = np.random.choice([0, 1, 2, 3], n, p=[0.02, 0.25, 0.60, 0.13])
    bedroom_abv    = np.random.choice([0, 1, 2, 3, 4, 5], n,
                                       p=[0.01, 0.05, 0.15, 0.55, 0.20, 0.04])
    tot_rms        = bedroom_abv + np.random.randint(2, 5, n)
    lot_area       = np.random.exponential(9000, n).clip(1000, 50000).round(0)
    neighborhood   = np.random.choice(
        ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst",
         "NridgHt", "NoRidge", "NWAmes", "Gilbert", "MeadowV"],
        n, p=[0.15, 0.12, 0.10, 0.09, 0.09, 0.09, 0.08, 0.07, 0.07, 0.04 + 0.10]
    )
    house_style    = np.random.choice(
        ["1Story", "2Story", "1.5Fin", "SLvl"],
        n, p=[0.50, 0.30, 0.12, 0.08]
    )
    exter_qual     = np.random.choice(["Ex", "Gd", "TA", "Fa"], n, p=[0.08, 0.33, 0.53, 0.06])
    central_air    = np.random.choice(["Y", "N"], n, p=[0.94, 0.06])

    # Neighborhood premium mapping
    nbhd_premium = {
        "NoRidge": 40000, "NridgHt": 35000, "Somerst": 20000, "Gilbert": 15000,
        "CollgCr": 10000, "NWAmes": 5000, "NAmes": 0, "OldTown": -10000,
        "Edwards": -15000, "MeadowV": -25000
    }
    qual_premium  = {"Ex": 30000, "Gd": 15000, "TA": 0, "Fa": -20000}
    air_premium   = {"Y": 5000, "N": -3000}

    # House price formula
    price = (
        50000
        + 65  * gr_liv_area
        + 9000 * overall_qual
        + 50  * (2024 - year_built)   # depreciation
        + 25  * total_bsmt_sf
        + 8000 * garage_cars
        + 15  * garage_area
        + 6000 * full_bath
        + 3000 * tot_rms
        + 0.5 * lot_area
        + np.array([nbhd_premium[n_] for n_ in neighborhood])
        + np.array([qual_premium[e]  for e  in exter_qual])
        + np.array([air_premium[c]   for c  in central_air])
        + np.random.normal(0, 15000, n)
    ).clip(50000, 755000).round(-2)

    df = pd.DataFrame({
        "GrLivArea":    gr_liv_area.astype(int),
        "OverallQual":  overall_qual,
        "YearBuilt":    year_built,
        "YearRemodAdd": year_remod,
        "TotalBsmtSF":  total_bsmt_sf.astype(int),
        "GarageCars":   garage_cars,
        "GarageArea":   garage_area.round(0).astype(int),
        "FullBath":     full_bath,
        "BedroomAbvGr": bedroom_abv,
        "TotRmsAbvGrd": tot_rms,
        "LotArea":      lot_area.astype(int),
        "Neighborhood": neighborhood,
        "HouseStyle":   house_style,
        "ExterQual":    exter_qual,
        "CentralAir":   central_air,
        "SalePrice":    price.astype(int),
    })

    df.to_csv("house_prices.csv", index=False)
    print(f"\n  Dataset created: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Price range: ${df['SalePrice'].min():,} – ${df['SalePrice'].max():,}")
    print(f"  Median price: ${df['SalePrice'].median():,.0f}")
    return df


# ─────────────────────────────────────────────────────────
#  2. DATA PREPROCESSING
# ─────────────────────────────────────────────────────────

def preprocess(df):
    print("\n" + "=" * 60)
    print("  STEP 1: DATA PREPROCESSING")
    print("=" * 60)

    df = df.copy()

    # Encode ordinal features
    exter_map  = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
    df["ExterQual_Enc"] = df["ExterQual"].map(exter_map)
    df["CentralAir_Enc"] = (df["CentralAir"] == "Y").astype(int)
    print("  ExterQual  : ordinal encoded (Ex=5 … Fa=2)")
    print("  CentralAir : binary encoded (Y=1, N=0)")

    # One-hot encode Neighborhood and HouseStyle
    df = pd.get_dummies(df, columns=["Neighborhood", "HouseStyle"], drop_first=True)
    bool_cols = df.select_dtypes(bool).columns
    df[bool_cols] = df[bool_cols].astype(int)
    print("  Neighborhood + HouseStyle: one-hot encoded")

    # Drop original categorical columns
    df = df.drop(columns=["ExterQual", "CentralAir"])

    # Feature: house age at sale
    df["HouseAge"]  = 2024 - df["YearBuilt"]
    df["YrsSinceRemod"] = 2024 - df["YearRemodAdd"]
    print("  Engineered: HouseAge, YrsSinceRemod")

    print(f"\n  Features after encoding: {df.shape[1] - 1}")
    return df


# ─────────────────────────────────────────────────────────
#  3. FEATURE SELECTION
# ─────────────────────────────────────────────────────────

def feature_selection(X_train, y_train, feature_names, k=15):
    print("\n" + "=" * 60)
    print("  STEP 2: FEATURE SELECTION (SelectKBest – F-regression)")
    print("=" * 60)

    selector = SelectKBest(score_func=f_regression, k=min(k, len(feature_names)))
    selector.fit(X_train, y_train)

    mask = selector.get_support()
    selected = [f for f, m in zip(feature_names, mask) if m]
    scores   = selector.scores_[mask]

    score_df = pd.DataFrame({"Feature": selected, "F-Score": scores}) \
                 .sort_values("F-Score", ascending=False)

    print(f"\n  Top {len(selected)} features selected:")
    print(score_df.to_string(index=False))

    return mask, selected


# ─────────────────────────────────────────────────────────
#  4. TRAIN/TEST SPLIT + SCALE
# ─────────────────────────────────────────────────────────

def prepare_splits(df):
    print("\n" + "=" * 60)
    print("  STEP 3: TRAIN / TEST SPLIT")
    print("=" * 60)

    X = df.drop(columns=["SalePrice"])
    y = df["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"  Training set  : {X_train.shape[0]} samples")
    print(f"  Test set      : {X_test.shape[0]} samples")
    print(f"  Features      : {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, X.columns


# ─────────────────────────────────────────────────────────
#  5. MODEL TRAINING
# ─────────────────────────────────────────────────────────

def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    # 5-fold CV on training set
    cv_scores = cross_val_score(model, X_train, y_train,
                                 cv=5, scoring="r2")

    return {
        "Model":       name,
        "RMSE":        rmse,
        "MAE":         mae,
        "R2":          r2,
        "CV_R2_Mean":  cv_scores.mean(),
        "CV_R2_Std":   cv_scores.std(),
        "Predictions": y_pred,
        "Model_Obj":   model,
    }


def train_all(X_train, X_test, y_train, y_test, X_tr_sc, X_te_sc):
    print("\n" + "=" * 60)
    print("  STEP 4: MODEL TRAINING & EVALUATION")
    print("=" * 60)

    results = []

    results.append(evaluate("Linear Regression",
                              LinearRegression(),
                              X_tr_sc, X_te_sc, y_train, y_test))

    results.append(evaluate("Ridge Regression",
                              Ridge(alpha=100),
                              X_tr_sc, X_te_sc, y_train, y_test))

    results.append(evaluate("Lasso Regression",
                              Lasso(alpha=100, max_iter=5000),
                              X_tr_sc, X_te_sc, y_train, y_test))

    results.append(evaluate("Decision Tree",
                              DecisionTreeRegressor(max_depth=8, min_samples_split=10, random_state=42),
                              X_train, X_test, y_train, y_test))

    results.append(evaluate("Random Forest",
                              RandomForestRegressor(n_estimators=150, max_depth=12,
                                                     random_state=42, n_jobs=-1),
                              X_train, X_test, y_train, y_test))

    results.append(evaluate("Gradient Boosting",
                              GradientBoostingRegressor(n_estimators=150, learning_rate=0.1,
                                                         max_depth=5, random_state=42),
                              X_train, X_test, y_train, y_test))

    print(f"\n  {'Model':<22} {'RMSE':>12} {'MAE':>12} {'R²':>8} {'CV R² (mean±std)':>20}")
    print("  " + "-" * 78)
    for r in results:
        print(f"  {r['Model']:<22} ${r['RMSE']:>11,.0f} ${r['MAE']:>11,.0f} "
              f"{r['R2']:>8.4f}  {r['CV_R2_Mean']:.4f} ± {r['CV_R2_Std']:.4f}")

    return results


# ─────────────────────────────────────────────────────────
#  6. VISUALISATIONS
# ─────────────────────────────────────────────────────────

def plot_results(results, y_test, feature_names, X_train, y_train):
    best = max(results, key=lambda x: x["R2"])
    print(f"\n  Best model: {best['Model']}  (R² = {best['R2']:.4f}, RMSE = ${best['RMSE']:,.0f})")

    # ── Plot 1: Model comparison ──────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("House Price Prediction – Model Comparison", fontsize=14, fontweight="bold")

    names  = [r["Model"] for r in results]
    rmses  = [r["RMSE"] for r in results]
    maes   = [r["MAE"] for r in results]
    r2s    = [r["R2"] for r in results]
    cv_means = [r["CV_R2_Mean"] for r in results]
    colors = ["#E74C3C" if n == best["Model"] else "#AED6F1" for n in names]

    axes[0].barh(names, rmses, color=colors)
    axes[0].set_title("RMSE (lower = better)")
    axes[0].set_xlabel("$")
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    axes[1].barh(names, r2s, color=colors)
    axes[1].set_title("R² Score (higher = better)")
    axes[1].set_xlabel("R²")
    axes[1].axvline(1.0, color="green", linestyle="--", alpha=0.4)

    x = np.arange(len(names))
    axes[2].bar(x - 0.2, r2s, 0.4, label="Test R²", color=colors)
    axes[2].bar(x + 0.2, cv_means, 0.4, label="CV R² (mean)", color="#F39C12", alpha=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=20, ha="right")
    axes[2].set_title("Test R² vs Cross-Validation R²")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("plot_01_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Saved: plot_01_model_comparison.png")

    # ── Plot 2: Actual vs Predicted ───────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Actual vs Predicted – {best['Model']}", fontsize=14, fontweight="bold")

    axes[0].scatter(y_test, best["Predictions"], alpha=0.4, s=25, color="#3498DB")
    lims = [min(y_test.min(), best["Predictions"].min()),
            max(y_test.max(), best["Predictions"].max())]
    axes[0].plot(lims, lims, "r--", linewidth=2, label="Perfect Fit")
    axes[0].set_xlabel("Actual Price ($)")
    axes[0].set_ylabel("Predicted Price ($)")
    axes[0].set_title(f"R² = {best['R2']:.4f}")
    axes[0].legend()
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))

    # Residuals
    residuals = y_test.values - best["Predictions"]
    axes[1].hist(residuals, bins=35, color="#9B59B6", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="#E74C3C", linestyle="--", linewidth=2)
    axes[1].set_xlabel("Residual (Actual – Predicted)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.savefig("plot_02_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: plot_02_actual_vs_predicted.png")

    # ── Plot 3: Feature Importance ────────────────────────────
    rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    importance = pd.Series(rf.feature_importances_, index=feature_names)
    top_importance = importance.nlargest(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors_fi = ["#E74C3C" if i == 0 else "#3498DB" if i < 5 else "#AED6F1"
                 for i in range(len(top_importance))]
    top_importance.sort_values().plot(kind="barh", ax=ax, color=colors_fi[::-1])
    ax.set_title("Top 15 Feature Importances – Random Forest", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("plot_03_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: plot_03_feature_importance.png")

    # ── Plot 4: Price distribution & correlation ──────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("House Price Distribution & Key Correlations", fontsize=14, fontweight="bold")

    axes[0].hist(y_test, bins=30, color="#27AE60", edgecolor="white", alpha=0.85, label="Test Set")
    axes[0].hist(best["Predictions"], bins=30, color="#E74C3C",
                  edgecolor="white", alpha=0.5, label="Predictions")
    axes[0].set_xlabel("Sale Price ($)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Actual vs Predicted Price Distribution")
    axes[0].legend()
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))

    # OverallQual vs Price scatter
    axes[1].scatter(
        pd.Series(range(1, 11)),
        [y_train[X_train["OverallQual"] == q].mean() for q in range(1, 11)],
        s=100, color="#F39C12", zorder=5, label="Mean Price"
    )
    axes[1].set_xlabel("Overall Quality (1–10)")
    axes[1].set_ylabel("Mean Sale Price ($)")
    axes[1].set_title("Quality Rating vs Mean Sale Price")
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
    axes[1].set_xticks(range(1, 11))

    plt.tight_layout()
    plt.savefig("plot_04_price_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: plot_04_price_analysis.png")


# ─────────────────────────────────────────────────────────
#  7. MAIN
# ─────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  SYNENT TECHNOLOGIES | TASK 8")
    print("  Machine Learning Model – House Price Prediction")
    print("=" * 60)

    df = create_house_dataset()
    df = preprocess(df)

    X_train, X_test, y_train, y_test, X_tr_sc, X_te_sc, feat_names = prepare_splits(df)

    mask, selected = feature_selection(X_tr_sc, y_train, feat_names)

    results = train_all(X_train, X_test, y_train, y_test, X_tr_sc, X_te_sc)

    print("\n  Generating visualisations...")
    plot_results(results, y_test, feat_names, X_train, y_train)

    print("\n  ML pipeline complete.")


if __name__ == "__main__":
    main()
