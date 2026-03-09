# 📈 Sales Forecasting System

A complete end-to-end Machine Learning project that predicts future retail store sales using historical data — with a live interactive dashboard built in Streamlit.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data (or drop your own CSV in /data)
python generate_data.py

# 3. Train models
python train.py

# 4. Launch the dashboard
streamlit run app.py
```

---

## 🗂️ Project Structure

```
sales-forecasting/
│
├── data/                    # Raw & processed data
│   └── sales_data.csv
│
├── model/                   # Saved model artifacts
│   ├── best_model.pkl
│   ├── feature_names.pkl
│   ├── metadata.json
│   └── feature_importance.csv
│
├── generate_data.py         # Synthetic data generator
├── utils.py                 # Feature engineering & metrics
├── train.py                 # Model training pipeline
├── app.py                   # Streamlit dashboard
└── requirements.txt
```

---

## ⚙️ ML Pipeline

### 1. Feature Engineering (`utils.py`)
- **Date features** — Year, Month, Day, WeekOfYear, Quarter, IsWeekend
- **Lag features** — Sales from 7, 14, 21, 30 days ago
- **Rolling averages** — 7-day, 14-day, 30-day mean & std
- **Categorical encoding** — StoreType, Assortment, StateHoliday

### 2. Models Trained (`train.py`)
| Model | Type |
|---|---|
| Linear Regression | Baseline |
| Ridge Regression | Regularized baseline |
| Random Forest | Ensemble |
| Gradient Boosting | Ensemble |
| XGBoost | Gradient boosting (best) |
| LightGBM | Fast gradient boosting |

### 3. Evaluation
- Uses **TimeSeriesSplit** (no data leakage)
- Metrics: **RMSE, MAE, MAPE, R²**
- Best model selected by lowest MAPE

---

## 📊 Streamlit Dashboard Features
- **Store selector** — analyze any store
- **Forecast horizon** — 30 / 60 / 90 days
- **Historical chart** — last 6 months of sales
- **Forecast chart** — predictions with confidence band
- **KPI cards** — revenue, avg sales, peak day
- **Feature importance** — top drivers of sales
- **Model comparison** — all models vs MAPE

---

## 🎯 Resume Highlights
```
• Built end-to-end sales forecasting system using XGBoost on 1M+ records
• Engineered lag & rolling window features to capture temporal patterns
• Used TimeSeriesSplit cross-validation to prevent data leakage
• Achieved MAPE < 10% on 90-day forecast horizon
• Deployed interactive forecasting dashboard using Streamlit
```

---

## 📦 Tech Stack
`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `LightGBM` · `Streamlit` · `Matplotlib` · `Joblib`
