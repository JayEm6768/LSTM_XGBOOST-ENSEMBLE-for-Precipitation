"""Loads the trained ensemble artifacts and runs inference and evaluation.

Preprocessing follows the training notebook
(LSTM_XGBoost_Ensemble_Precipitation_STATIC.ipynb) step for step:

    1. Box-Cox on (precipitation + 1) with the saved lambda.
    2. Min-Max scaling of the Box-Cox values with the saved scaler (LSTM input).
    3. Unscaled Box-Cox values for XGBoost.
    4. A sliding window of the previous 70 days per prediction (split_sequences).
    5. Ensemble = saved inverse-RMSE weights applied to the two outputs.
    6. Inverse Box-Cox back to inches.

All parameters come from the saved artifacts; nothing is fitted here.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import boxcox as boxcox_apply
from scipy.special import inv_boxcox
from scipy.stats import kurtosis, pearsonr, skew
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

# Folder under models/ to load. Defaults to v2_prefinal (configuration D); override with
# the PRECIP_MODEL_DIR environment variable, e.g.
#     PRECIP_MODEL_DIR=v2_static_xgb_experiment streamlit run app.py
ACTIVE_MODEL_NAME = os.environ.get("PRECIP_MODEL_DIR", "v2_prefinal").strip() or "v2_prefinal"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / ACTIVE_MODEL_NAME
REQUIRED_ARTIFACTS = {
    "metadata": MODEL_DIR / "metadata.json",
    "lstm_model": MODEL_DIR / "lstm_model.keras",
    "xgboost_model": MODEL_DIR / "xgboost_model.json",
    "scaler": MODEL_DIR / "scaler.joblib",
}

# Optional: one XGBoost model per lead day (trained directly on y[t+h]). Model folders
# without them, such as v2_static, only produce the one-day forecast.
FORECAST_HORIZON = 7
HORIZON_ARTIFACTS = {
    h: MODEL_DIR / f"xgboost_model_h{h}.json" for h in range(1, FORECAST_HORIZON + 1)
}

RAIN_INTENSITY_BINS = [-np.inf, 1e-9, 0.2, 0.5, np.inf]
# Must match the notebook's labels exactly: metadata.json keys its per-band results on them.
RAIN_INTENSITY_LABELS = [
    "No Rain (0 in)",
    "Light (0-0.2 in)",
    "Moderate (0.2-0.5 in)",
    "Heavy (>0.5 in)",
]


class ArtifactsMissingError(Exception):
    """Raised when one or more saved model artifacts cannot be found on disk."""


class UploadValidationError(Exception):
    """Raised when an uploaded file does not match the format the model expects."""


def missing_artifacts() -> list[str]:
    """Describe each required artifact file that is missing."""
    missing = []
    for name, path in REQUIRED_ARTIFACTS.items():
        if not path.exists():
            missing.append(f"{name} (expected at {path})")
    return missing


@dataclass
class Artifacts:
    metadata: dict
    lstm_model: object
    xgb_model: object
    scaler: object
    window_size: int
    box_cox_lambda: float
    weight_lstm: float
    weight_xgb: float
    # Empty when the model folder has no per-horizon models.
    horizon_models: dict = field(default_factory=dict)
    horizon_weights: dict = field(default_factory=dict)

    @property
    def supports_multi_day(self) -> bool:
        return len(self.horizon_models) > 0


def load_metadata() -> dict:
    """Read metadata.json without importing TensorFlow or XGBoost."""
    path = REQUIRED_ARTIFACTS["metadata"]
    if not path.exists():
        raise ArtifactsMissingError(f"The model's metadata file is missing (expected at {path}).")
    return json.loads(path.read_text(encoding="utf-8"))


def load_artifacts() -> Artifacts:
    """Load the LSTM, XGBoost model(s), scaler and metadata.

    Raises ArtifactsMissingError if a required file is missing.
    """
    missing = missing_artifacts()
    if missing:
        raise ArtifactsMissingError(
            "The saved model files this page needs are not present. Missing: "
            + "; ".join(missing)
            + ". Run the training notebook (LSTM_XGBoost_Ensemble_Precipitation_STATIC.ipynb) "
            f"to produce the models/{ACTIVE_MODEL_NAME} artifacts, then reload this page."
        )

    # Heavy imports are deferred so pages that only need metadata stay fast.
    import joblib
    import tensorflow as tf
    import xgboost as xgb

    metadata = json.loads(REQUIRED_ARTIFACTS["metadata"].read_text(encoding="utf-8"))
    lstm_model = tf.keras.models.load_model(REQUIRED_ARTIFACTS["lstm_model"])
    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(str(REQUIRED_ARTIFACTS["xgboost_model"]))
    scaler = joblib.load(REQUIRED_ARTIFACTS["scaler"])

    # Per-horizon models are used only if all lead days are present.
    horizon_models: dict = {}
    horizon_weights: dict = {}
    if all(p.exists() for p in HORIZON_ARTIFACTS.values()):
        for h, path in HORIZON_ARTIFACTS.items():
            m = xgb.XGBRegressor()
            m.load_model(str(path))
            horizon_models[h] = m
        # Per-lead inverse-RMSE weights; fall back to the one-day weights if absent.
        per_lead = metadata.get("ensemble", {}).get("per_lead_weights", {}).get("direct", [])
        for row in per_lead:
            horizon_weights[int(row["lead"])] = (float(row["w_lstm"]), float(row["w_xgb"]))
        for h in horizon_models:
            horizon_weights.setdefault(
                h,
                (
                    float(metadata["ensemble"]["weight_lstm"]),
                    float(metadata["ensemble"]["weight_xgb"]),
                ),
            )

    return Artifacts(
        metadata=metadata,
        lstm_model=lstm_model,
        xgb_model=xgb_model,
        scaler=scaler,
        window_size=int(metadata["lstm_config"]["window_size"]),
        box_cox_lambda=float(metadata["preprocessing"]["box_cox_lambda"]),
        weight_lstm=float(metadata["ensemble"]["weight_lstm"]),
        weight_xgb=float(metadata["ensemble"]["weight_xgb"]),
        horizon_models=horizon_models,
        horizon_weights=horizon_weights,
    )


def boxcox1p_transform(data: np.ndarray, lam: float) -> np.ndarray:
    """Box-Cox of (data + 1) with a fixed lambda, as boxcox1p() in training."""
    return boxcox_apply(np.asarray(data, dtype=float) + 1.0, lam)


def inv_boxcox1p(bcdata: np.ndarray, lam: float) -> np.ndarray:
    """Inverse Box-Cox, minus 1, clipped just below the asymptote.

    With a negative lambda the inverse is undefined at or above -1/lambda
    (about 0.695 for the current model). The quantile XGBoost model can predict
    past that point, so values are clipped instead of becoming NaN.
    """
    bc = np.asarray(bcdata, dtype=float)
    if lam < 0:
        bc = np.minimum(bc, (-1.0 / lam) - 1e-9)
    return inv_boxcox(bc, lam) - 1.0


def split_sequences(series: np.ndarray, window: int):
    """Sliding windows as in the notebook: x[i] = series[i:i+window], y[i] = series[i+window]."""
    x, y = [], []
    for i in range(len(series)):
        end = i + window
        if end > len(series) - 1:
            break
        x.append(series[i:end])
        y.append(series[end])
    return np.array(x), np.array(y)


DATE_COLUMN_ALIASES = {"date", "dates", "day"}
PRCP_COLUMN_ALIASES = {"prcp", "precip", "precipitation", "rain", "rainfall"}


def validate_and_prepare(df: pd.DataFrame, window_size: int) -> pd.DataFrame:
    """Validate an upload and return DATE (datetime) and PRCP (float), sorted by date.

    Raises UploadValidationError with a message the user can act on.
    """
    if df.empty:
        raise UploadValidationError(
            "The file has no rows. Upload a CSV with at least one row of data."
        )

    columns_lower = {c.lower().strip(): c for c in df.columns}

    date_col = None
    for alias in DATE_COLUMN_ALIASES:
        if alias in columns_lower:
            date_col = columns_lower[alias]
            break

    prcp_col = None
    for alias in PRCP_COLUMN_ALIASES:
        if alias in columns_lower:
            prcp_col = columns_lower[alias]
            break

    if date_col is None or prcp_col is None:
        raise UploadValidationError(
            "The file needs a date column and a precipitation column. Found columns: "
            + ", ".join(str(c) for c in df.columns)
            + ". Rename the date column to DATE and the precipitation column (in inches) to PRCP, then upload again."
        )

    clean = df[[date_col, prcp_col]].copy()
    clean.columns = ["DATE", "PRCP"]

    try:
        clean["DATE"] = pd.to_datetime(clean["DATE"], dayfirst=True, errors="raise")
    except Exception as exc:
        raise UploadValidationError(
            "The date column could not be read as dates. Use a consistent format such as "
            "DD/MM/YYYY or YYYY-MM-DD for every row, then upload again."
        ) from exc

    clean["PRCP"] = pd.to_numeric(clean["PRCP"], errors="coerce")
    if clean["PRCP"].isna().any():
        bad_rows = int(clean["PRCP"].isna().sum())
        raise UploadValidationError(
            f"The precipitation column has {bad_rows} value(s) that are not numbers. "
            "Every row needs a numeric precipitation amount in inches (use 0 for a dry day), "
            "then upload again."
        )

    if (clean["PRCP"] < 0).any():
        raise UploadValidationError(
            "The precipitation column has negative values. Precipitation cannot be less than "
            "zero. Correct those rows and upload again."
        )

    clean = clean.dropna(subset=["DATE"]).sort_values("DATE")
    duplicate_count = int(clean["DATE"].duplicated().sum())
    if duplicate_count:
        raise UploadValidationError(
            f"The date column has {duplicate_count} repeated date(s). Each row needs one unique "
            "day, with no gaps filled by more than one entry. Remove the duplicates and upload again."
        )

    clean = clean.reset_index(drop=True)

    if len(clean) < window_size:
        raise UploadValidationError(
            f"The file has {len(clean)} day(s) of data. The model needs at least {window_size} "
            "consecutive days of daily precipitation to build one prediction, because each "
            f"forecast looks back over the prior {window_size} days. Add more rows and upload again."
        )

    return clean


def gap_summary(df: pd.DataFrame) -> str | None:
    """Describe gaps in the daily date sequence, or None if there are none.

    Informational only: the model treats rows as consecutive days either way.
    """
    deltas = df["DATE"].diff().dropna().dt.days
    gaps = int((deltas > 1).sum())
    if gaps == 0:
        return None
    largest = int(deltas.max())
    return (
        f"The date column has {gaps} gap(s) where more than one day passes between rows "
        f"(the largest gap skips {largest} days). The model treats every row as one consecutive "
        "day regardless of the calendar date, so predictions spanning a gap should be read with "
        "that in mind."
    )


def safe_mape(y_true, y_pred, min_actual=0.1):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true >= min_actual
    if mask.sum() == 0:
        return float("nan"), 0
    pct_errors = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    return float(np.mean(pct_errors) * 100.0), int(mask.sum())


def evaluate_all(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape, mape_n = safe_mape(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
    corr = float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 1 else float("nan")
    expl_var = explained_variance_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
    resid = y_pred - y_true
    bias = float(np.mean(resid))
    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "mape_n": mape_n,
        "r2": r2,
        "pearson_r": corr,
        "explained_variance": float(expl_var),
        "bias": bias,
        "residual_mean": bias,
        "residual_std": float(np.std(resid)) if len(resid) else float("nan"),
        "residual_skew": float(skew(resid)) if len(resid) > 2 else float("nan"),
        "residual_kurtosis": float(kurtosis(resid)) if len(resid) > 2 else float("nan"),
        # Forecast vs observed spread shows whether the forecast is close to constant.
        "pred_sd": float(np.std(y_pred)) if len(y_pred) else float("nan"),
        "actual_sd": float(np.std(y_true)) if len(y_true) else float("nan"),
    }


def _safe_div(num, den):
    return float(num) / float(den) if den not in (0, 0.0) and np.isfinite(den) else float("nan")


def skill_score(y_true, y_pred, y_ref, metric: str = "mse") -> float:
    """1 - error(model) / error(reference), as in the retuned evaluation notebook."""
    yt = np.asarray(y_true, dtype=float)
    if metric == "mae":
        m = np.mean(np.abs(yt - np.asarray(y_pred, dtype=float)))
        r = np.mean(np.abs(yt - np.asarray(y_ref, dtype=float)))
    else:
        m = np.mean((yt - np.asarray(y_pred, dtype=float)) ** 2)
        r = np.mean((yt - np.asarray(y_ref, dtype=float)) ** 2)
        if metric == "rmse":
            m, r = math.sqrt(m), math.sqrt(r)
    return _safe_div(r - m, r)


def mase(y_true, y_pred, scale_series, m: int = 1) -> float:
    """MAE divided by the MAE of a one-step naive forecast on `scale_series`."""
    s = np.asarray(scale_series, dtype=float)
    if len(s) <= m:
        return float("nan")
    q = np.mean(np.abs(s[m:] - s[:-m]))
    return _safe_div(
        np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))), q
    )


def kling_gupta(y_true, y_pred) -> dict:
    """Kling-Gupta efficiency and its components.

    r: correlation; beta: ratio of means; gamma: ratio of coefficients of
    variation. KGE = 1 is perfect; below about -0.41 is worse than the mean.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) < 2:
        return {"kge": float("nan"), "r": float("nan"), "beta": float("nan"), "gamma": float("nan")}
    mu_t, mu_p = float(np.mean(yt)), float(np.mean(yp))
    sd_t, sd_p = float(np.std(yt)), float(np.std(yp))
    r = float(pearsonr(yt, yp)[0]) if sd_t > 0 and sd_p > 0 else float("nan")
    beta = _safe_div(mu_p, mu_t)
    gamma = _safe_div(sd_p / mu_p if mu_p else float("nan"), sd_t / mu_t if mu_t else float("nan"))
    if not all(np.isfinite([r, beta, gamma])):
        return {"kge": float("nan"), "r": r, "beta": beta, "gamma": gamma}
    kge = 1.0 - math.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2)
    return {"kge": kge, "r": r, "beta": beta, "gamma": gamma}


def willmott_d(y_true, y_pred) -> float:
    """Willmott's index of agreement (0 to 1)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mu = float(np.mean(yt))
    denom = float(np.sum((np.abs(yp - mu) + np.abs(yt - mu)) ** 2))
    return 1.0 - _safe_div(float(np.sum((yt - yp) ** 2)), denom)


def reference_forecasts(
    clean_df: pd.DataFrame, window: int, train_mean: float | None = None
) -> dict:
    """No-model reference forecasts aligned to the backtest days.

    Persistence repeats the previous day, climatology uses the mean of the
    first `window` days, and "always zero" forecasts no rain.
    """
    prcp = clean_df["PRCP"].to_numpy(dtype=float)
    n = len(prcp) - window
    if n <= 0:
        return {}
    idx = np.arange(window, window + n)
    refs = {
        "Persistence (yesterday)": prcp[idx - 1],
        "Climatology (history mean)": np.full(n, float(np.mean(prcp[:window]))),
        "Always zero": np.zeros(n),
    }
    if train_mean is not None and np.isfinite(train_mean):
        refs["Training mean"] = np.full(n, float(train_mean))
    return refs


def ensemble_gain(metrics_by_model: dict) -> pd.DataFrame:
    """Compare the ensemble with the better of its two components, per metric.

    A weighted average of two forecasts falls between them, so the useful
    comparison is against the stronger component.
    """
    rows = []
    for label, key, lower_better in (
        ("RMSE", "rmse", True),
        ("MAE", "mae", True),
        ("MAPE (%)", "mape", True),
        ("R2", "r2", False),
        ("Forecast spread", "pred_sd", None),
    ):
        lstm, xgb_, ens = (metrics_by_model[m][key] for m in ("LSTM", "XGBoost", "Ensemble"))
        if lower_better is None:
            rows.append(
                {
                    "Metric": label,
                    "LSTM": lstm,
                    "XGBoost": xgb_,
                    "Ensemble": ens,
                    "Best component": float("nan"),
                    "Ensemble beats it": "",
                }
            )
            continue
        best = min(lstm, xgb_) if lower_better else max(lstm, xgb_)
        beats = (ens < best) if lower_better else (ens > best)
        rows.append(
            {
                "Metric": label,
                "LSTM": lstm,
                "XGBoost": xgb_,
                "Ensemble": ens,
                "Best component": best,
                "Ensemble beats it": "yes" if beats else "no",
            }
        )
    return pd.DataFrame(rows)


EVENT_THRESHOLDS = [0.0, 0.5, 2.0, 5.0]


def event_detection(y_true, y_pred, thresholds=EVENT_THRESHOLDS) -> pd.DataFrame:
    """Categorical scores (POD, FAR, CSI, HSS) and AUC at each rainfall threshold.

    Same definitions as the training notebook. AUC is threshold-free and
    unaffected by rescaling the forecast.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rows = []
    for thr in thresholds:
        obs = y_true > thr
        fc = y_pred > thr
        a = int(np.sum(obs & fc))  # hits
        b = int(np.sum(~obs & fc))  # false alarms
        c = int(np.sum(obs & ~fc))  # misses
        d = int(np.sum(~obs & ~fc))  # correct negatives
        pod = a / (a + c) if (a + c) else float("nan")
        far = b / (a + b) if (a + b) else float("nan")
        csi = a / (a + b + c) if (a + b + c) else float("nan")
        denom = (a + c) * (c + d) + (a + b) * (b + d)
        hss = (2.0 * (a * d - b * c) / denom) if denom else float("nan")
        try:
            auc = (
                float(roc_auc_score(obs.astype(int), y_pred))
                if obs.any() and (~obs).any()
                else float("nan")
            )
        except ValueError:
            auc = float("nan")
        rows.append(
            {
                "Threshold (in)": thr,
                "N events": int(obs.sum()),
                "hits": a,
                "false alarms": b,
                "misses": c,
                "POD": pod,
                "FAR": far,
                "CSI": csi,
                "HSS": hss,
                "AUC": auc,
            }
        )
    return pd.DataFrame(rows)


def rainfall_intensity_performance(y_true, y_pred) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    buckets = np.asarray(pd.cut(y_true, bins=RAIN_INTENSITY_BINS, labels=RAIN_INTENSITY_LABELS))
    rows = []
    for label in RAIN_INTENSITY_LABELS:
        mask = buckets == label
        n = int(mask.sum())
        if n == 0:
            nan = float("nan")
            rows.append({"Intensity": label, "N": 0, "RMSE": nan, "MAE": nan, "MAPE (%)": nan})
            continue
        rmse_b = math.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
        mae_b = mean_absolute_error(y_true[mask], y_pred[mask])
        if label == "No Rain (0 in)":
            mape_b = float("nan")
        else:
            mape_b, _ = safe_mape(y_true[mask], y_pred[mask], min_actual=1e-9)
        rows.append({"Intensity": label, "N": n, "RMSE": rmse_b, "MAE": mae_b, "MAPE (%)": mape_b})
    return pd.DataFrame(rows)


@dataclass
class InferenceResult:
    backtest_dates: np.ndarray
    backtest_actual: np.ndarray | None
    backtest_lstm: np.ndarray
    backtest_xgb: np.ndarray
    backtest_ensemble: np.ndarray
    forecast_date: pd.Timestamp
    forecast_lstm: float
    forecast_xgb: float
    forecast_ensemble: float
    # Columns: Lead day, Date, LSTM, XGBoost, Ensemble. None without per-horizon models.
    forecast_7day: pd.DataFrame | None = None
    # Prediction time over the uploaded file. Training times come from metadata.
    lstm_predict_seconds: float = float("nan")
    xgb_predict_seconds: float = float("nan")


# Cost and benefit (objective 1.3.1.1.5, section 2.5.1):
#
#     cost effectiveness = (error of XGBoost alone - error of ensemble) / dT
#
# dT is the ensemble's extra training time over XGBoost alone, i.e. the LSTM
# training time, read from metadata. Positive means the extra time paid off.

# Lower is better for all three, so benefit = xgboost - ensemble.
_BENEFIT_MEASURES = (("rmse", "RMSE"), ("mae", "MAE"), ("mape", "MAPE (%)"))


def cost_effectiveness(metrics_xgb: dict, metrics_ens: dict, delta_t: float) -> list[dict]:
    """Benefit and cost effectiveness per error measure. Negative values are kept."""
    rows = []
    for key, label in _BENEFIT_MEASURES:
        a, b = metrics_xgb.get(key), metrics_ens.get(key)
        if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
            continue
        benefit = float(a) - float(b)
        rows.append(
            {
                "Measure": label,
                "Accuracy gained": benefit,
                "Cost effectiveness": (
                    benefit / delta_t
                    if delta_t and np.isfinite(delta_t) and delta_t > 0
                    else float("nan")
                ),
            }
        )
    return rows


def band_benefit(table_xgb: pd.DataFrame, table_ens: pd.DataFrame) -> dict:
    """MAE gained by the ensemble over XGBoost alone, per rainfall band. Empty bands are skipped."""
    out = {}
    for label in RAIN_INTENSITY_LABELS:
        rx = table_xgb[table_xgb["Intensity"] == label]
        re_ = table_ens[table_ens["Intensity"] == label]
        if rx.empty or re_.empty:
            continue
        a, b = rx["MAE"].iloc[0], re_["MAE"].iloc[0]
        if not np.isfinite(a) or not np.isfinite(b):
            continue
        out[label] = float(a) - float(b)
    return out


def _recorded_cost_benefit(md: dict) -> dict | None:
    """Normalise the cost-benefit block across notebook versions; None if absent.

    The prefinal notebook nests it under cost/benefit; earlier ones use flat
    per-band keys.
    """
    cb = md.get("cost_benefit_tradeoff")
    if not cb:
        return None

    if "cost" in cb and "benefit" in cb:  # prefinal
        cost, ben = cb.get("cost", {}), cb.get("benefit", {})
        vs = ben.get("vs_xgboost_alone", {})
        overall = {k: vs.get(k) for k in ("rmse", "mae", "mape") if vs.get(k) is not None}
        by_band = dict(vs.get("mae_by_band") or {})
        delta_t = cost.get("lstm_train_seconds")
        xgb_t = cost.get("xgboost_train_seconds")
        extra = {
            "total_pipeline_seconds": cost.get("total_pipeline_seconds"),
            "ms_per_day": cost.get("ms_per_day_forecast"),
        }
    else:  # static / retuned
        vs = cb.get("ensemble_vs_xgboost_alone", {})
        overall = {}
        if vs.get("rmse_benefit") is not None:
            overall["rmse"] = vs["rmse_benefit"]
        if vs.get("mae_benefit_overall") is not None:
            overall["mae"] = vs["mae_benefit_overall"]
        by_band = {}
        for suffix, label in (
            ("no_rain", "No Rain (0 in)"),
            ("moderate", "Moderate (0.2-0.5 in)"),
            ("heavy", "Heavy (>0.5 in)"),
        ):
            v = vs.get("mae_benefit_" + suffix)
            if v is not None:
                by_band[label] = v
        delta_t = cb.get("lstm_train_seconds")
        xgb_t = cb.get("xgboost_train_seconds")
        extra = {"total_pipeline_seconds": None, "ms_per_day": None}

    if delta_t is None:
        return None
    delta_t = float(delta_t)
    xgb_t = float(xgb_t) if xgb_t is not None else float("nan")
    return {
        "delta_t": delta_t,
        "xgb_train_seconds": xgb_t,
        "ensemble_train_seconds": delta_t + xgb_t,
        "overall": overall,
        "by_band": by_band,
        **extra,
    }


def training_summary(artifacts) -> dict:
    """Recorded training-time results from metadata, in one shape for all notebooks.

    Accepts an Artifacts object or the metadata dict. The static pipeline stores
    test metrics under "evaluation"; prefinal uses "evaluation_1day" and also
    records the hyperparameter search and multi-day results.
    """
    md = artifacts if isinstance(artifacts, dict) else artifacts.metadata
    ev = md.get("evaluation_1day") or md.get("evaluation") or {}

    out = {
        "model_type": md.get("model_type", "unknown"),
        "evaluation": {k: ev[k] for k in ("lstm", "xgboost", "ensemble") if k in ev},
        "n_scored_days": ev.get("n_scored_days"),
        "baseline": md.get("baseline_reference", {}),
        "lstm_config": md.get("lstm_config", {}),
        "xgboost_config": md.get("xgboost_config", {}),
        "preprocessing": md.get("preprocessing", {}),
        "ensemble": md.get("ensemble", {}),
        "search": md.get("hyperparameter_search"),
        "multi_horizon": md.get("multi_horizon"),
        "cost": md.get("computational_cost", {}),
        "cost_benefit": _recorded_cost_benefit(md),
    }

    # The XGBoost config layout differs between notebooks.
    xc = out["xgboost_config"]
    if "fit_strategy" in xc:
        booster = xc["fit_strategy"].get("booster", "?")
        obj = xc.get("objective", {}).get("objective", "?")
        out["xgb_description"] = f"{booster} / {obj}"
    else:
        objective = "reg:pseudohubererror" if "huber_slope" in xc else "?"
        out["xgb_description"] = f"gbtree / {objective}"

    return out


def multi_day_forecast(
    lstm_series: np.ndarray,
    xgb_series: np.ndarray,
    last_date: pd.Timestamp,
    artifacts: Artifacts,
) -> pd.DataFrame | None:
    """Forecast the next FORECAST_HORIZON days from the last window.

    XGBoost uses a separate model per lead day (direct strategy), which keeps
    the day-7 spread close to day 1; a recursive rollout loses about 15% of it.
    The LSTM has no per-horizon models and is rolled forward recursively, as in
    training. Each lead day uses its own inverse-RMSE weights.
    """
    if not artifacts.supports_multi_day:
        return None

    window = artifacts.window_size
    lam = artifacts.box_cox_lambda

    lstm_window = lstm_series[-window:].copy()
    xgb_window = xgb_series[-window:].reshape(1, window)

    rows = []
    for h in sorted(artifacts.horizon_models):
        # LSTM: one recursive step in scaled Box-Cox space.
        step_scaled = artifacts.lstm_model.predict(
            lstm_window.reshape(1, window, 1), verbose=0
        ).flatten()
        step_bc = artifacts.scaler.inverse_transform(step_scaled.reshape(-1, 1))[:, 0]
        lstm_h = float(inv_boxcox1p(step_bc, lam)[0])
        lstm_window = np.concatenate([lstm_window[1:], step_scaled])

        # XGBoost: this lead's model on the original window.
        xgb_h = float(inv_boxcox1p(artifacts.horizon_models[h].predict(xgb_window), lam)[0])

        w_lstm, w_xgb = artifacts.horizon_weights.get(
            h, (artifacts.weight_lstm, artifacts.weight_xgb)
        )
        rows.append(
            {
                "Lead day": h,
                "Date": pd.Timestamp(last_date) + pd.Timedelta(days=h),
                "LSTM": max(lstm_h, 0.0),
                "XGBoost": max(xgb_h, 0.0),
                "Ensemble": max(w_lstm * lstm_h + w_xgb * xgb_h, 0.0),
            }
        )

    return pd.DataFrame(rows)


def run_inference(clean_df: pd.DataFrame, artifacts: Artifacts) -> InferenceResult:
    """Run the ensemble on a validated series.

    Returns a walk-forward backtest over every day that has a full window
    before it, plus the forecast for the day after the last date (and the
    seven-day outlook when per-horizon models are available).
    """
    window = artifacts.window_size
    lam = artifacts.box_cox_lambda

    prcp = clean_df["PRCP"].to_numpy(dtype=float)
    bc = boxcox1p_transform(prcp, lam)
    scaled = artifacts.scaler.transform(bc.reshape(-1, 1))[:, 0]

    xgb_series = bc
    lstm_series = scaled

    x_lstm, y_lstm_bc = split_sequences(lstm_series, window)
    x_lag, y_lag_bc = split_sequences(xgb_series, window)

    if len(x_lstm) > 0:
        x_lstm_r = x_lstm.reshape(-1, window, 1)
        t0 = time.perf_counter()
        lstm_pred_scaled = artifacts.lstm_model.predict(x_lstm_r, verbose=0)
        lstm_predict_seconds = time.perf_counter() - t0
        lstm_pred_bc = artifacts.scaler.inverse_transform(lstm_pred_scaled)[:, 0]
        backtest_lstm = inv_boxcox1p(lstm_pred_bc, lam)

        t0 = time.perf_counter()
        xgb_pred_bc = artifacts.xgb_model.predict(x_lag)
        xgb_predict_seconds = time.perf_counter() - t0
        backtest_xgb = inv_boxcox1p(xgb_pred_bc, lam)

        backtest_ensemble = (
            artifacts.weight_lstm * backtest_lstm + artifacts.weight_xgb * backtest_xgb
        )
        backtest_actual = inv_boxcox1p(y_lag_bc, lam)
        backtest_dates = clean_df["DATE"].to_numpy()[window : window + len(backtest_lstm)]
    else:
        lstm_predict_seconds = float("nan")
        xgb_predict_seconds = float("nan")
        backtest_lstm = np.array([])
        backtest_xgb = np.array([])
        backtest_ensemble = np.array([])
        backtest_actual = None
        backtest_dates = np.array([])

    last_window_lstm = lstm_series[-window:].reshape(1, window, 1)
    last_window_xgb = xgb_series[-window:].reshape(1, window)

    forecast_lstm_scaled = artifacts.lstm_model.predict(last_window_lstm, verbose=0)
    forecast_lstm_bc = artifacts.scaler.inverse_transform(forecast_lstm_scaled)[:, 0]
    forecast_lstm = float(inv_boxcox1p(forecast_lstm_bc, lam)[0])

    forecast_xgb_bc = artifacts.xgb_model.predict(last_window_xgb)
    forecast_xgb = float(inv_boxcox1p(forecast_xgb_bc, lam)[0])

    forecast_ensemble = artifacts.weight_lstm * forecast_lstm + artifacts.weight_xgb * forecast_xgb
    last_date = pd.Timestamp(clean_df["DATE"].iloc[-1])
    forecast_date = last_date + pd.Timedelta(days=1)

    forecast_7day = multi_day_forecast(lstm_series, xgb_series, last_date, artifacts)

    return InferenceResult(
        backtest_dates=backtest_dates,
        backtest_actual=backtest_actual,
        backtest_lstm=backtest_lstm,
        backtest_xgb=backtest_xgb,
        backtest_ensemble=backtest_ensemble,
        forecast_date=forecast_date,
        forecast_lstm=forecast_lstm,
        forecast_xgb=forecast_xgb,
        forecast_ensemble=forecast_ensemble,
        forecast_7day=forecast_7day,
        lstm_predict_seconds=lstm_predict_seconds,
        xgb_predict_seconds=xgb_predict_seconds,
    )
