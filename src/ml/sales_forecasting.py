"""Time-series sales forecasting comparing Naive Baseline, Ridge, Random Forest & Gradient Boosting."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error guarded against zero actuals."""
    mask = np.abs(y_true) > 1e-6
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def prepare_time_series(orders_master: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """Aggregate valid order revenue into a regular continuous time series."""
    valid = orders_master[orders_master["is_valid_sale"]].copy()
    if valid.empty:
        return pd.DataFrame(columns=["ds", "y", "orders"])

    valid["order_purchase_timestamp"] = pd.to_datetime(valid["order_purchase_timestamp"])
    ts = (
        valid.set_index("order_purchase_timestamp")
        .resample(freq)
        .agg(y=("order_revenue", "sum"), orders=("order_id", "nunique"))
        .reset_index()
        .rename(columns={"order_purchase_timestamp": "ds"})
    )
    # Trim leading/trailing empty boundary weeks with partial data
    ts = ts[ts["y"] > 0].reset_index(drop=True)
    if len(ts) > 2:
        ts = ts.iloc[:-1].reset_index(drop=True)
    return ts


def _build_lag_features(ts: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal calendar, lag, and rolling-mean features."""
    df = ts.copy()
    df["time_idx"] = np.arange(len(df))
    df["month"] = df["ds"].dt.month
    df["week_of_year"] = df["ds"].dt.isocalendar().week.astype(int)
    df["sin_week"] = np.sin(2 * np.pi * df["week_of_year"] / 52.0)
    df["cos_week"] = np.cos(2 * np.pi * df["week_of_year"] / 52.0)
    df["lag_1"] = df["y"].shift(1)
    df["lag_2"] = df["y"].shift(2)
    df["lag_4"] = df["y"].shift(4)
    df["rolling_mean_4"] = df["y"].shift(1).rolling(4).mean()
    df["rolling_std_4"] = df["y"].shift(1).rolling(4).std().fillna(0.0)
    return df


FEATURE_COLS = [
    "time_idx",
    "month",
    "sin_week",
    "cos_week",
    "lag_1",
    "lag_2",
    "lag_4",
    "rolling_mean_4",
    "rolling_std_4",
]


def run_sales_forecasting(
    orders_master: pd.DataFrame,
    horizon_weeks: int = 8,
    test_ratio: float = 0.22,
) -> Dict[str, Any]:
    """Train, chronologically evaluate, and compare forecasting models on weekly revenue.

    Models evaluated:
    1. Baseline (Naive 4-Week Moving Average)
    2. Ridge Regression (linear trend + seasonality + lags)
    3. Random Forest Regressor
    4. Gradient Boosting Regressor
    """
    ts = prepare_time_series(orders_master, freq="W")
    if len(ts) < 20:
        raise ValueError(
            f"Need at least 20 weekly observations for reliable time-series modeling; found {len(ts)}."
        )

    feat_df = _build_lag_features(ts).dropna().reset_index(drop=True)
    if len(feat_df) < 14:
        raise ValueError("Insufficient history after constructing lag features.")

    split_idx = max(8, int(len(feat_df) * (1.0 - test_ratio)))
    split_idx = min(split_idx, len(feat_df) - 4)

    train = feat_df.iloc[:split_idx].copy()
    test = feat_df.iloc[split_idx:].copy()

    X_train, y_train = train[FEATURE_COLS], train["y"].to_numpy()
    X_test, y_test = test[FEATURE_COLS], test["y"].to_numpy()

    candidates = {
        "Ridge Regression": Ridge(alpha=2.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=160, max_depth=6, random_state=42, min_samples_leaf=2
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.06, max_depth=3, random_state=42
        ),
    }

    metrics_rows: List[Dict[str, Any]] = []
    test_preds: Dict[str, np.ndarray] = {}

    # 1. Baseline: 4-week rolling mean (strictly lagged)
    baseline_pred = test["rolling_mean_4"].to_numpy()
    test_preds["Baseline (4-Wk MA)"] = baseline_pred
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))
    metrics_rows.append(
        {
            "model": "Baseline (4-Wk MA)",
            "mae": round(float(mean_absolute_error(y_test, baseline_pred)), 2),
            "rmse": round(baseline_rmse, 2),
            "mape_pct": round(_mape(y_test, baseline_pred), 2),
        }
    )

    fitted_models = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), a_min=0.0, a_max=None)
        test_preds[name] = pred
        fitted_models[name] = model
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        metrics_rows.append(
            {
                "model": name,
                "mae": round(float(mean_absolute_error(y_test, pred)), 2),
                "rmse": round(rmse, 2),
                "mape_pct": round(_mape(y_test, pred), 2),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_rmse = float(metrics_df.iloc[0]["rmse"])
    improvement_vs_baseline = round(
        100.0 * (baseline_rmse - best_rmse) / max(1e-6, baseline_rmse), 2
    )

    # Assemble chronological comparison frame
    comparison_df = test[["ds", "y"]].copy().rename(columns={"y": "actual"})
    for m_name, preds in test_preds.items():
        comparison_df[m_name] = np.round(preds, 2)

    # Retrain best ML model on full history for future multi-step recursive forecast
    # (If baseline wins RMSE, still expose best ML forecast alongside baseline note.)
    forecast_model_name = (
        best_model_name if best_model_name in fitted_models else str(metrics_df[metrics_df["model"].isin(fitted_models)].iloc[0]["model"])
    )
    final_model = candidates[forecast_model_name]
    final_model.fit(feat_df[FEATURE_COLS], feat_df["y"].to_numpy())

    history_y = list(ts["y"].to_numpy())
    last_date = ts["ds"].iloc[-1]
    last_time_idx = int(feat_df["time_idx"].iloc[-1])
    future_rows = []

    residual_std = float(np.std(y_test - test_preds.get(forecast_model_name, baseline_pred)))
    for step in range(1, int(horizon_weeks) + 1):
        next_ds = last_date + pd.Timedelta(weeks=step)
        woy = int(next_ds.isocalendar().week)
        lag_1 = history_y[-1]
        lag_2 = history_y[-2]
        lag_4 = history_y[-4] if len(history_y) >= 4 else np.mean(history_y)
        r_mean_4 = float(np.mean(history_y[-4:]))
        r_std_4 = float(np.std(history_y[-4:]))

        X_next = pd.DataFrame(
            [
                {
                    "time_idx": last_time_idx + step,
                    "month": next_ds.month,
                    "sin_week": np.sin(2 * np.pi * woy / 52.0),
                    "cos_week": np.cos(2 * np.pi * woy / 52.0),
                    "lag_1": lag_1,
                    "lag_2": lag_2,
                    "lag_4": lag_4,
                    "rolling_mean_4": r_mean_4,
                    "rolling_std_4": r_std_4,
                }
            ]
        )
        pred_val = float(max(0.0, final_model.predict(X_next)[0]))
        band = 1.28 * residual_std * np.sqrt(1 + 0.08 * (step - 1))  # ~80% heuristic band
        history_y.append(pred_val)
        future_rows.append(
            {
                "ds": next_ds,
                "forecast": round(pred_val, 2),
                "lower_80": round(max(0.0, pred_val - band), 2),
                "upper_80": round(pred_val + band, 2),
            }
        )

    future_df = pd.DataFrame(future_rows)

    return {
        "history": ts,
        "train_end_date": str(train["ds"].max().date()),
        "test_start_date": str(test["ds"].min().date()),
        "metrics": metrics_df,
        "best_model_name": best_model_name,
        "forecast_model_name": forecast_model_name,
        "rmse_improvement_vs_baseline_pct": improvement_vs_baseline,
        "test_comparison": comparison_df,
        "future_forecast": future_df,
    }
