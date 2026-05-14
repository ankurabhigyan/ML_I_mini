# ============================================================
#  Ola Bike Ride Bookings — Forecasting with 4 ML Models
#  Models: XGBoost | Random Forest | Decision Tree | KNN
# ============================================================
#
#  Requirements:
#    pip install pandas numpy scikit-learn xgboost matplotlib seaborn
#
#  Run:
#    python ola_bike_forecast.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

# ─────────────────────────────────────────────
# 1. LOAD & FEATURE ENGINEER
# ─────────────────────────────────────────────
print("=" * 60)
print("  Ola Bike Forecasting — Loading Data")
print("=" * 60)

CSV_PATH = "1778687619080_ola.csv"   # <- put your CSV in the same folder

df = pd.read_csv(CSV_PATH)
df["datetime"] = pd.to_datetime(df["datetime"])

# Extract temporal features (critical for time-series ML models)
df["hour"]        = df["datetime"].dt.hour
df["day"]         = df["datetime"].dt.day
df["month"]       = df["datetime"].dt.month
df["weekday"]     = df["datetime"].dt.weekday          # 0=Mon, 6=Sun
df["is_weekend"]  = df["weekday"].isin([5, 6]).astype(int)
df["year"]        = df["datetime"].dt.year

# Lag features — give models memory of recent demand
df = df.sort_values("datetime").reset_index(drop=True)
df["lag_1h"]  = df["count"].shift(1)    # demand 1 hour ago
df["lag_24h"] = df["count"].shift(24)   # demand same hour yesterday
df["lag_168h"]= df["count"].shift(168)  # demand same hour last week

# Rolling averages
df["rolling_3h"]  = df["count"].shift(1).rolling(3).mean()
df["rolling_24h"] = df["count"].shift(1).rolling(24).mean()

df.dropna(inplace=True)
print(f"  Dataset shape after feature engineering: {df.shape}")

# ─────────────────────────────────────────────
# 2. FEATURES & TARGET
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "season", "weather", "temp", "humidity", "windspeed",
    "hour", "day", "month", "weekday", "is_weekend", "year",
    "lag_1h", "lag_24h", "lag_168h", "rolling_3h", "rolling_24h"
]
TARGET = "count"

X = df[FEATURE_COLS]
y = df[TARGET]

# ─────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT (time-ordered)
# ─────────────────────────────────────────────
# We keep the last 20% of time as test — never shuffle time-series data!
split_idx = int(len(df) * 0.80)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"  Train size: {len(X_train)}  |  Test size: {len(X_test)}")

# Scale for KNN (distance-based, sensitive to scale)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 4. DEFINE & TRAIN MODELS
# ─────────────────────────────────────────────
print("\n  Training models...\n")

models = {
    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    ),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=10,
        min_samples_leaf=5,
        random_state=42
    ),
    "KNN": KNeighborsRegressor(
        n_neighbors=7,
        weights="distance",
        n_jobs=-1
    ),
}

results  = {}
y_preds  = {}

for name, model in models.items():
    # KNN uses scaled data
    X_tr = X_train_scaled if name == "KNN" else X_train
    X_te = X_test_scaled  if name == "KNN" else X_test

    model.fit(X_tr, y_train)
    preds = model.predict(X_te)
    preds = np.clip(preds, 0, None)   # bookings can't be negative

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / (y_test + 1e-9))) * 100

    results[name]  = {"MAE": mae, "RMSE": rmse, "R²": r2, "MAPE%": mape}
    y_preds[name]  = preds
    print(f"  [{name}]  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.3f}  MAPE={mape:.1f}%")

# ─────────────────────────────────────────────
# 5. RESULTS TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL COMPARISON")
print("=" * 60)
results_df = pd.DataFrame(results).T.round(3)
results_df["Rank (R²)"] = results_df["R²"].rank(ascending=False).astype(int)
results_df = results_df.sort_values("R²", ascending=False)
print(results_df.to_string())

# ─────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────
COLORS = {
    "XGBoost":       "#2ecc71",
    "Random Forest": "#3498db",
    "Decision Tree": "#e67e22",
    "KNN":           "#e74c3c",
}

fig = plt.figure(figsize=(22, 20))
fig.suptitle("Ola Bike Ride Demand — ML Model Forecasting Report",
             fontsize=17, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

test_dates = df["datetime"].iloc[split_idx:].reset_index(drop=True)
PLOT_N = 300   # show first 300 test points for clarity

# ── Plot 1: Actual vs Predicted (all 4 models) ──────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(test_dates[:PLOT_N], y_test.values[:PLOT_N],
         color="black", linewidth=1.5, label="Actual", zorder=5)
for name, preds in y_preds.items():
    ax1.plot(test_dates[:PLOT_N], preds[:PLOT_N],
             color=COLORS[name], linewidth=1, alpha=0.75,
             linestyle="--", label=name)
ax1.set_title("Actual vs Predicted — First 300 Test Hours", fontsize=13)
ax1.set_xlabel("Datetime")
ax1.set_ylabel("Ride Count")
ax1.legend(loc="upper right")
ax1.grid(alpha=0.3)

# ── Plot 2: Bar chart — Metrics ──────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
x = np.arange(len(results_df))
bar_width = 0.35
rmse_vals = results_df["RMSE"].values
mae_vals  = results_df["MAE"].values
b1 = ax2.bar(x - bar_width/2, rmse_vals, bar_width,
             color=[COLORS[n] for n in results_df.index], label="RMSE", alpha=0.9)
b2 = ax2.bar(x + bar_width/2, mae_vals, bar_width,
             color=[COLORS[n] for n in results_df.index], label="MAE",
             alpha=0.55, edgecolor="black", linewidth=0.7)
ax2.set_xticks(x)
ax2.set_xticklabels(results_df.index, rotation=15, ha="right")
ax2.set_title("Error Metrics by Model (lower = better)", fontsize=12)
ax2.set_ylabel("Error (ride count)")
ax2.legend()
ax2.grid(axis="y", alpha=0.3)
for bar in b1:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

# ── Plot 3: R² bar chart ─────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
r2_vals = results_df["R²"].values
bars = ax3.barh(results_df.index, r2_vals,
                color=[COLORS[n] for n in results_df.index], alpha=0.85)
ax3.set_xlim(0, 1.05)
ax3.axvline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
ax3.set_title("R² Score by Model (higher = better)", fontsize=12)
ax3.set_xlabel("R² Score")
ax3.grid(axis="x", alpha=0.3)
for bar, val in zip(bars, r2_vals):
    ax3.text(val + 0.005, bar.get_y() + bar.get_height()/2,
             f"{val:.3f}", va="center", fontsize=9)

# ── Plot 4 & 5: Residual distributions ──────────────────────
ax4 = fig.add_subplot(gs[2, 0])
for name, preds in y_preds.items():
    residuals = y_test.values - preds
    ax4.hist(residuals, bins=50, alpha=0.55,
             color=COLORS[name], label=name, edgecolor="none")
ax4.axvline(0, color="black", linewidth=1.2, linestyle="--")
ax4.set_title("Residual Distribution (Actual − Predicted)", fontsize=12)
ax4.set_xlabel("Residual")
ax4.set_ylabel("Frequency")
ax4.legend()
ax4.grid(alpha=0.3)

# ── Plot 5: XGBoost Feature Importance ───────────────────────
ax5 = fig.add_subplot(gs[2, 1])
xgb_model   = models["XGBoost"]
importances = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS)
importances = importances.sort_values(ascending=True).tail(12)
importances.plot(kind="barh", ax=ax5, color="#2ecc71", alpha=0.85)
ax5.set_title("XGBoost — Top Feature Importances", fontsize=12)
ax5.set_xlabel("Importance Score")
ax5.grid(axis="x", alpha=0.3)

plt.savefig("ola_forecast_report.png", dpi=150, bbox_inches="tight")
print("\n  Chart saved → ola_forecast_report.png")
plt.show()

# ─────────────────────────────────────────────
# 7. INSIGHT SUMMARY
# ─────────────────────────────────────────────
best_model = results_df["R²"].idxmax()
print("\n" + "=" * 60)
print("  INSIGHT SUMMARY")
print("=" * 60)
print(f"  ✅  Best model : {best_model}  (R² = {results_df.loc[best_model,'R²']:.3f})")
print(f"  ⚠️   Worst model: {results_df['R²'].idxmin()}")
print("""
  Why XGBoost / Random Forest tend to win here:
    • They handle non-linear patterns (peak hours, weekends)
    • Ensemble = many trees vote → reduces overfitting
    • Feature importance reveals which signals matter most

  Why Decision Tree is weaker:
    • Single tree → prone to overfitting or underfitting
    • Cannot extrapolate beyond training range

  Why KNN struggles:
    • Distance metric ignores temporal ordering
    • Sensitive to irrelevant features
    • Slow on large datasets
""")
