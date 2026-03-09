"""
train.py
Train and evaluate multiple ML models for sales forecasting.
Run: python train.py
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model    import LinearRegression, Ridge
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing   import StandardScaler

try:
    from xgboost  import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMRegressor
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

from utils import engineer_features, get_feature_columns, evaluate_model

# ─────────────────────────────────────────
# Load & Prepare Data
# ─────────────────────────────────────────

def load_data():
    path = "data/sales_data.csv"
    if not os.path.exists(path):
        print("⚠️  data/sales_data.csv not found. Running generate_data.py...")
        import generate_data
        generate_data.generate_sales_data()

    df = pd.read_csv(path, parse_dates=["Date"])
    print(f"✅ Loaded {len(df):,} rows from {path}")
    return df


def prepare_data(df):
    # Only open days
    df = df[df["Open"] == 1].copy()

    df = engineer_features(df)
    df = df.dropna()

    FEATURES = get_feature_columns()
    # Keep only features that exist
    FEATURES = [f for f in FEATURES if f in df.columns]

    X = df[FEATURES]
    y = df["Sales"]
    dates = df["Date"]

    return X, y, dates, FEATURES


# ─────────────────────────────────────────
# Define Models
# ─────────────────────────────────────────

def get_models():
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=10,
            min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5,
            learning_rate=0.05, random_state=42
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbosity=0
        )
    if LGBM_AVAILABLE:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1
        )
    return models


# ─────────────────────────────────────────
# Train with TimeSeriesSplit
# ─────────────────────────────────────────

def train_and_evaluate(X, y, models):
    tscv    = TimeSeriesSplit(n_splits=5)
    results = {}

    for name, model in models.items():
        print(f"\n🔄 Training {name}...")
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            preds = np.maximum(preds, 0)

            metrics = evaluate_model(y_val, preds)
            fold_metrics.append(metrics)

        # Average across folds
        avg = {
            k: round(np.mean([m[k] for m in fold_metrics]), 4)
            for k in fold_metrics[0]
        }
        results[name] = avg
        print(f"   RMSE: {avg['RMSE']:,.0f} | MAE: {avg['MAE']:,.0f} | MAPE: {avg['MAPE']:.2f}% | R²: {avg['R2']:.4f}")

    return results


# ─────────────────────────────────────────
# Train Best Model on Full Data & Save
# ─────────────────────────────────────────

def train_final_model(X, y, results, models, feature_names):
    # Pick best model by MAPE
    best_name = min(results, key=lambda k: results[k]["MAPE"])
    print(f"\n🏆 Best model: {best_name} (MAPE: {results[best_name]['MAPE']:.2f}%)")

    best_model = models[best_name]
    best_model.fit(X, y)

    os.makedirs("model", exist_ok=True)
    joblib.dump(best_model, "model/best_model.pkl")
    joblib.dump(feature_names, "model/feature_names.pkl")

    # Save results + metadata
    meta = {
        "best_model": best_name,
        "metrics": results[best_name],
        "all_results": results,
        "features": feature_names,
    }
    with open("model/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Model saved to model/best_model.pkl")
    print(f"✅ Metadata saved to model/metadata.json")
    return best_model, best_name


# ─────────────────────────────────────────
# Feature Importance
# ─────────────────────────────────────────

def save_feature_importance(model, feature_names, model_name):
    import matplotlib.pyplot as plt

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_)
    else:
        return

    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importance})
    fi_df = fi_df.sort_values("Importance", ascending=False).head(15)
    fi_df.to_csv("model/feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(fi_df["Feature"][::-1], fi_df["Importance"][::-1], color="#4F8EF7")
    ax.set_title(f"Top 15 Feature Importances — {model_name}", fontsize=14)
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig("model/feature_importance.png", dpi=150)
    plt.close()
    print("✅ Feature importance saved.")


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  🚀 Sales Forecasting — Model Training Pipeline")
    print("=" * 55)

    df = load_data()
    X, y, dates, features = prepare_data(df)
    print(f"   Features: {len(features)} | Samples: {len(X):,}")

    models  = get_models()
    results = train_and_evaluate(X, y, models)

    print("\n📊 Final Comparison:")
    print(f"{'Model':<22} {'RMSE':>10} {'MAE':>10} {'MAPE%':>8} {'R²':>8}")
    print("-" * 62)
    for name, m in results.items():
        print(f"{name:<22} {m['RMSE']:>10,.0f} {m['MAE']:>10,.0f} {m['MAPE']:>8.2f} {m['R2']:>8.4f}")

    best_model, best_name = train_final_model(X, y, results, models, features)
    save_feature_importance(best_model, features, best_name)

    print("\n✅ Training complete! Run: streamlit run app.py")
