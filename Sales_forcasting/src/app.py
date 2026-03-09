"""
app.py
Sales Forecasting Dashboard — Streamlit App
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import joblib
import json
import os
import warnings
warnings.filterwarnings("ignore")

from utils import engineer_features, get_feature_columns

# ─────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

# ─────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f8f9ff;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border-left: 4px solid #4F8EF7;
    }
    .metric-label { font-size: 0.8rem; color: #888; font-weight: 600; text-transform: uppercase; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #1a1a2e; }
    .section-title { font-size: 1.1rem; font-weight: 600; color: #333; margin: 1rem 0 0.5rem; }
    .stAlert > div { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Load Resources
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists("model/best_model.pkl"):
        return None, None, None
    model    = joblib.load("model/best_model.pkl")
    features = joblib.load("model/feature_names.pkl")
    with open("model/metadata.json") as f:
        meta = json.load(f)
    return model, features, meta


@st.cache_data
def load_data():
    if not os.path.exists("data/sales_data.csv"):
        return None
    df = pd.read_csv("data/sales_data.csv", parse_dates=["Date"])
    return df


def metric_card(label, value, col):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────
# Forecast Generator
# ─────────────────────────────────────────
def generate_forecast(df, store_id, model, feature_names, horizon_days):
    store_df = df[df["Store"] == store_id].copy()
    last_date = store_df["Date"].max()

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon_days, freq="D"
    )

    store_meta = store_df.iloc[0][["StoreType", "Assortment", "CompetitionDistance"]]

    future_rows = pd.DataFrame({
        "Date":                future_dates,
        "Store":               store_id,
        "Sales":               0,
        "Open":                [0 if d.dayofweek == 6 else 1 for d in future_dates],
        "Promo":               [1 if i % 7 in [0, 1] else 0 for i in range(horizon_days)],
        "StateHoliday":        "0",
        "SchoolHoliday":       0,
        "DayOfWeek":           [d.dayofweek + 1 for d in future_dates],
        "StoreType":           store_meta["StoreType"],
        "Assortment":          store_meta["Assortment"],
        "CompetitionDistance": store_meta["CompetitionDistance"],
    })

    combined = pd.concat([store_df, future_rows], ignore_index=True)
    combined = engineer_features(combined)
    combined = combined.dropna()

    future_only = combined[combined["Date"] > last_date].copy()
    available_features = [f for f in feature_names if f in future_only.columns]

    X_future = future_only[available_features]
    preds = model.predict(X_future)
    preds = np.maximum(preds, 0)
    future_only["Predicted_Sales"] = preds
    future_only.loc[future_only["Open"] == 0, "Predicted_Sales"] = 0

    return future_only[["Date", "Predicted_Sales", "Open"]]


# ─────────────────────────────────────────
# Plots
# ─────────────────────────────────────────
def plot_historical(hist_df, store_id):
    fig, ax = plt.subplots(figsize=(12, 3.5))
    recent = hist_df.tail(180)
    ax.plot(recent["Date"], recent["Sales"], color="#4F8EF7", linewidth=1.2, alpha=0.85)
    ax.fill_between(recent["Date"], recent["Sales"], alpha=0.12, color="#4F8EF7")
    ax.set_title(f"Store {store_id} — Historical Sales (Last 6 Months)", fontsize=12)
    ax.set_ylabel("Sales (₹)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.xticks(rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def plot_forecast(hist_df, forecast_df, store_id):
    fig, ax = plt.subplots(figsize=(12, 4))
    recent = hist_df.tail(60)
    ax.plot(recent["Date"], recent["Sales"], color="#4F8EF7", linewidth=1.5, label="Historical", zorder=3)

    fcast = forecast_df[forecast_df["Open"] == 1]
    ax.plot(fcast["Date"], fcast["Predicted_Sales"], color="#FF6B6B",
            linewidth=2, linestyle="--", label="Forecast", zorder=4)
    ax.fill_between(fcast["Date"],
                    fcast["Predicted_Sales"] * 0.92,
                    fcast["Predicted_Sales"] * 1.08,
                    alpha=0.15, color="#FF6B6B", label="±8% Confidence")

    ax.axvline(recent["Date"].max(), color="#aaa", linestyle=":", linewidth=1.5)
    ax.set_title(f"Store {store_id} — Sales Forecast", fontsize=12)
    ax.set_ylabel("Sales (₹)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.xticks(rotation=30)
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def plot_feature_importance():
    path = "model/feature_importance.csv"
    if not os.path.exists(path):
        return None
    fi_df = pd.read_csv(path).head(12)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#4F8EF7" if i < 3 else "#A8C8F8" for i in range(len(fi_df))]
    ax.barh(fi_df["Feature"][::-1], fi_df["Importance"][::-1], color=colors[::-1])
    ax.set_title("Top Feature Importances", fontsize=11)
    ax.set_xlabel("Importance Score")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def plot_model_comparison(meta):
    results = meta.get("all_results", {})
    if not results:
        return None
    names  = list(results.keys())
    mapes  = [results[n]["MAPE"] for n in names]
    colors = ["#FF6B6B" if n == meta["best_model"] else "#A8C8F8" for n in names]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    bars = ax.bar(names, mapes, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_title("Model Comparison — MAPE % (lower is better)", fontsize=11)
    ax.set_ylabel("MAPE %")
    for bar, val in zip(bars, mapes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=20)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────
# Main App
# ─────────────────────────────────────────
def main():
    # Header
    st.markdown('<div class="main-header">📈 Sales Forecasting Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predict future store sales using Machine Learning</div>', unsafe_allow_html=True)

    model, feature_names, meta = load_model()
    df = load_data()

    # ── Setup Check ──
    if df is None:
        st.error("❌ No data found. Please run: `python generate_data.py`")
        st.code("python generate_data.py\npython train.py", language="bash")
        return

    if model is None:
        st.warning("⚠️ No trained model found. Please run: `python train.py`")
        st.code("python train.py", language="bash")
        return

    df_open = df[df["Open"] == 1]
    store_ids = sorted(df["Store"].unique().tolist())

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        st.markdown("---")

        store_id = st.selectbox("🏪 Select Store", store_ids, index=0)
        horizon  = st.selectbox("🔮 Forecast Horizon", [30, 60, 90], index=0,
                                 format_func=lambda x: f"{x} days")
        show_table = st.checkbox("Show Forecast Table", value=False)

        st.markdown("---")
        st.markdown("### 🏆 Best Model")
        st.success(f"**{meta['best_model']}**")

        st.markdown("### 📊 CV Metrics")
        m = meta["metrics"]
        st.metric("MAPE",  f"{m['MAPE']:.2f}%")
        st.metric("RMSE",  f"{m['RMSE']:,.0f}")
        st.metric("R²",    f"{m['R2']:.4f}")

    # ── Store Stats ──
    store_df = df_open[df_open["Store"] == store_id]
    avg_sales  = store_df["Sales"].mean()
    max_sales  = store_df["Sales"].max()
    total_days = len(store_df)
    promo_pct  = store_df["Promo"].mean() * 100

    st.markdown(f"### 🏪 Store {store_id} Overview")
    c1, c2, c3, c4 = st.columns(4)
    metric_card("Avg Daily Sales",   f"₹{avg_sales:,.0f}",  c1)
    metric_card("Peak Day Sales",    f"₹{max_sales:,.0f}",  c2)
    metric_card("Days in Dataset",   f"{total_days:,}",      c3)
    metric_card("Promo Coverage",    f"{promo_pct:.1f}%",    c4)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Historical Chart ──
    st.markdown('<div class="section-title">📅 Historical Sales</div>', unsafe_allow_html=True)
    fig_hist = plot_historical(store_df, store_id)
    st.pyplot(fig_hist, use_container_width=True)
    plt.close()

    # ── Generate Forecast ──
    with st.spinner(f"Generating {horizon}-day forecast..."):
        forecast_df = generate_forecast(df, store_id, model, feature_names, horizon)

    # ── Forecast Metrics ──
    fcast_open = forecast_df[forecast_df["Open"] == 1]
    total_forecasted  = fcast_open["Predicted_Sales"].sum()
    avg_forecasted    = fcast_open["Predicted_Sales"].mean()
    peak_forecasted   = fcast_open["Predicted_Sales"].max()
    promo_days_future = int(horizon * 0.3)

    st.markdown(f'<div class="section-title">🔮 {horizon}-Day Forecast Summary</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    metric_card("Total Forecasted Revenue",  f"₹{total_forecasted:,.0f}",  c1)
    metric_card("Avg Forecasted Daily Sales", f"₹{avg_forecasted:,.0f}",   c2)
    metric_card("Peak Forecasted Day",        f"₹{peak_forecasted:,.0f}",  c3)
    metric_card("Promo Days Planned",          f"{promo_days_future}",      c4)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Forecast Chart ──
    st.markdown('<div class="section-title">📈 Forecast Chart</div>', unsafe_allow_html=True)
    fig_fc = plot_forecast(store_df, forecast_df, store_id)
    st.pyplot(fig_fc, use_container_width=True)
    plt.close()

    # ── Forecast Table ──
    if show_table:
        st.markdown('<div class="section-title">📋 Forecast Table</div>', unsafe_allow_html=True)
        table_df = fcast_open[["Date", "Predicted_Sales"]].copy()
        table_df["Date"]            = table_df["Date"].dt.strftime("%Y-%m-%d")
        table_df["Predicted_Sales"] = table_df["Predicted_Sales"].round(0).astype(int)
        table_df.columns            = ["Date", "Predicted Sales (₹)"]
        st.dataframe(table_df, use_container_width=True, height=300)

    # ── Feature Importance & Model Comparison ──
    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-title">🔍 Feature Importance</div>', unsafe_allow_html=True)
        fig_fi = plot_feature_importance()
        if fig_fi:
            st.pyplot(fig_fi, use_container_width=True)
            plt.close()

    with col_right:
        st.markdown('<div class="section-title">🏆 Model Comparison</div>', unsafe_allow_html=True)
        fig_mc = plot_model_comparison(meta)
        if fig_mc:
            st.pyplot(fig_mc, use_container_width=True)
            plt.close()

    # ── Footer ──
    st.markdown("---")
    st.caption("📌 Built with Python · Scikit-learn · XGBoost · Streamlit | Sales Forecasting Project")


if __name__ == "__main__":
    main()
