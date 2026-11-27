"""Cached access to the saved model and the numbers derived from it.

The model takes about ten seconds to load, so it is loaded once per server
process and shared by all pages. Loading starts in a background thread when the
site opens, which usually hides the wait behind the upload step.
"""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import streamlit as st

import inference

_lock = threading.Lock()
_artifacts = None
_load_error: Exception | None = None
_thread: threading.Thread | None = None


def _load_once():
    global _artifacts, _load_error
    with _lock:
        if _artifacts is None:
            try:
                _artifacts = inference.load_artifacts()
                _load_error = None
            except Exception as exc:  # re-raised by get_artifacts()
                _load_error = exc


def start_background_load():
    """Start loading the model in the background. Safe to call on every rerun."""
    global _thread
    if _artifacts is not None or _thread is not None or inference.missing_artifacts():
        return
    _thread = threading.Thread(target=_load_once, name="model-warmup", daemon=True)
    _thread.start()


def artifacts_ready() -> bool:
    return _artifacts is not None


def get_artifacts():
    """Return the loaded model, waiting for the background load if needed."""
    if _artifacts is None:
        _load_once()
    if _artifacts is None:
        raise _load_error or inference.ArtifactsMissingError("The saved model could not be loaded.")
    return _artifacts


@st.cache_data(show_spinner=False)
def get_metadata() -> dict:
    return inference.load_metadata()


@st.cache_data(show_spinner=False)
def get_training_summary() -> dict:
    return inference.training_summary(get_metadata())


def window_size() -> int:
    return int(get_metadata()["lstm_config"]["window_size"])


@st.cache_data(show_spinner=False, max_entries=4)
def compute_performance(actual, lstm, xgb, ens, prcp, window: int) -> dict:
    """All metrics for the Performance page, computed once per uploaded file."""
    actual = np.asarray(actual, float)
    preds = {
        "LSTM": np.asarray(lstm, float),
        "XGBoost": np.asarray(xgb, float),
        "Ensemble": np.asarray(ens, float),
    }
    metrics = {m: inference.evaluate_all(actual, p) for m, p in preds.items()}

    out = {
        "metrics": metrics,
        "gain": inference.ensemble_gain(metrics),
        "kge": {m: inference.kling_gupta(actual, p) for m, p in preds.items()},
        "willmott": {m: inference.willmott_d(actual, p) for m, p in preds.items()},
        "intensity": {
            m: inference.rainfall_intensity_performance(actual, p) for m, p in preds.items()
        },
        "events": {m: inference.event_detection(actual, p) for m, p in preds.items()},
        "refs": {},
        "mase": {m: float("nan") for m in preds},
    }

    if prcp is not None:
        prcp = np.asarray(prcp, float)
        out["mase"] = {m: inference.mase(actual, p, prcp) for m, p in preds.items()}
        try:
            out["refs"] = inference.reference_forecasts(pd.DataFrame({"PRCP": prcp}), window)
        except Exception:
            out["refs"] = {}
    return out
