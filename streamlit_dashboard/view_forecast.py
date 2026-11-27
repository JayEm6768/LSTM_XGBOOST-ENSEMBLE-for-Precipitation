"""Forecast page: upload a CSV, run the saved ensemble, show the forecast and backtest."""

import io

import numpy as np
import pandas as pd
import streamlit as st

import charts
import inference
import state
import ui
from glossary import define
from theme import page_header

STATE_RESULT = "forecast_result"
STATE_CLEAN_DF = "forecast_clean_df"
STATE_FILENAME = "forecast_filename"

STEPS = ["Upload your file", "Read the forecast", "Check how reliable it is"]

# Chart windows in days. Long files have thousands of days, so "All" is opt-in.
RANGES = {"Last 3 months": 92, "Last 12 months": 366, "Last 5 years": 1827, "All": None}


def sample_csv_bytes() -> bytes:
    dates = pd.date_range("2020-01-01", periods=90, freq="D")
    rng = np.random.default_rng(7)
    values = np.round(np.clip(rng.exponential(scale=0.15, size=len(dates)) - 0.1, 0, None), 2)
    sample = pd.DataFrame({"DATE": dates.strftime("%d/%m/%Y"), "PRCP": values})
    buf = io.StringIO()
    sample.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _clear_forecast_state():
    for key in (STATE_RESULT, STATE_CLEAN_DF, STATE_FILENAME):
        st.session_state.pop(key, None)


def _rain_band(value: float) -> str:
    """Rainfall-intensity band label for a forecast value."""
    v = max(float(value), 0.0)
    return str(
        pd.cut([v], bins=inference.RAIN_INTENSITY_BINS, labels=inference.RAIN_INTENSITY_LABELS)[0]
    )


def _fix_hint(text: str):
    st.markdown(
        f'<div class="note-box critical">{text}<br><br><b>How to fix it:</b> open your file '
        "in Excel or a text editor and compare it with the sample CSV on this page. It needs "
        "exactly two columns named DATE and PRCP, one row per day, numbers only in PRCP.</div>",
        unsafe_allow_html=True,
    )


# Results


def _render_headline(result: inference.InferenceResult, artifacts):
    ens = max(result.forecast_ensemble, 0)
    st.markdown(
        f"""
<div class="answer-card">
  <div class="label">Ensemble forecast for {result.forecast_date.strftime("%A, %d %B %Y")}</div>
  <div class="value">{ens:.2f} <small>inches of rain</small></div>
  <span class="band">Rainfall category: {_rain_band(ens)}</span>
</div>
        """,
        unsafe_allow_html=True,
    )

    fc_col1, fc_col2, fc_col3, fc_col4 = st.columns(4)
    fc_col1.metric("Forecast date", str(result.forecast_date.date()))
    fc_col2.metric("LSTM estimate (in)", f"{max(result.forecast_lstm, 0):.2f}", help=define("LSTM"))
    fc_col3.metric(
        "XGBoost estimate (in)", f"{max(result.forecast_xgb, 0):.2f}", help=define("XGBoost")
    )
    fc_col4.metric("Ensemble forecast (in)", f"{ens:.2f}", help=define("Ensemble"))

    st.caption(
        f"Ensemble forecast combines the two estimates using the locked weights "
        f"(LSTM {artifacts.weight_lstm:.2f}, XGBoost {artifacts.weight_xgb:.2f}) set during "
        "training. Negative raw outputs from the inverse transform are shown as zero, since "
        "precipitation cannot be negative."
    )


def _render_seven_day(table: pd.DataFrame):
    """Seven-day outlook. Only the one-day forecast is evaluated in the study."""
    ui.answers(
        "What could the next week look like?",
        "Each row is one day ahead. Use the Ensemble column. Treat this as a rough outlook: "
        "it is not more precise for nearer days.",
    )
    st.markdown(
        "The one-day forecast above is what this study evaluates. The seven-day outlook below "
        "is a practical extension: each lead day is produced by its own model, trained directly "
        "on the value that many days ahead, so no forecast is fed back into another.",
    )

    display = table.copy()
    display["Date"] = display["Date"].dt.date
    for col in ("LSTM", "XGBoost", "Ensemble"):
        display[col] = display[col].map(lambda v: f"{v:.2f}")
    display = display.rename(
        columns={"LSTM": "LSTM (in)", "XGBoost": "XGBoost (in)", "Ensemble": "Ensemble (in)"}
    )
    ui.table(display)

    st.altair_chart(
        charts.outlook_lines(table[["Date", "LSTM", "XGBoost", "Ensemble"]]), width="stretch"
    )
    ui.chart_note("seven_day")

    spread = float(table["Ensemble"].max() - table["Ensemble"].min())
    st.caption(
        "Read this as an outlook rather than a sharpening forecast. Measured on the held-out "
        "test period, forecast error is essentially flat from lead day 1 to lead day 7, so a "
        "day-7 figure is not meaningfully less accurate than a day-1 one -- but neither is it "
        f"more informative. Across these seven days the ensemble spans {spread:.2f} in."
    )


def _history_frame(result) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(result.backtest_dates),
            "Actual": result.backtest_actual,
            "LSTM": np.clip(result.backtest_lstm, 0, None),
            "XGBoost": np.clip(result.backtest_xgb, 0, None),
            "Ensemble": np.clip(result.backtest_ensemble, 0, None),
        }
    ).set_index("Date")


def _render_history(result):
    ui.answers(
        "If you had used this model on the past days in your file, how close would it have been?",
        "The grey line is the rain that actually fell; the coloured lines are the forecasts. "
        "The closer they sit, the better. The scores below the chart cover your whole file.",
    )
    st.markdown(
        '<p class="dek">For every day in your file that has a full seventy day window of '
        "history before it, the model produces a prediction that can be compared against the "
        "actual value also present in your file. This is a walk forward check, not a training "
        "step.</p>",
        unsafe_allow_html=True,
    )

    chart_df = _history_frame(result)
    span = (
        st.segmented_control(
            "Period shown in the chart",
            list(RANGES),
            default="Last 12 months",
            key="fc_range",
        )
        or "Last 12 months"
    )
    days = RANGES[span]
    shown = (
        chart_df
        if days is None
        else chart_df[chart_df.index > chart_df.index.max() - pd.Timedelta(days=days)]
    )
    st.altair_chart(charts.history_lines(shown), width="stretch")
    ui.chart_note("history")
    ui.reading_note(
        f"Showing {len(shown):,} of {len(chart_df):,} days. Choose a longer period above to see "
        "more; the scores below always use every day."
    )

    metrics = inference.evaluate_all(result.backtest_actual, result.backtest_ensemble)
    st.markdown("##### Ensemble accuracy on your file")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("RMSE (in)", f"{metrics['rmse']:.3f}", help=define("RMSE"))
    m2.metric("MAE (in)", f"{metrics['mae']:.3f}", help=define("MAE"))
    mape_display = "not available" if np.isnan(metrics["mape"]) else f"{metrics['mape']:.1f}%"
    m3.metric(
        "MAPE",
        mape_display,
        help="Computed only on days with at least 0.1 inch of actual rain. " + define("MAPE"),
    )
    m4.metric("R2", f"{metrics['r2']:.3f}", help=define("R2"))
    m5.metric(
        "Bias (in)",
        f"{metrics['bias']:+.3f}",
        help="Mean of predicted minus actual. Positive means the model tends to over predict.",
    )
    ui.reading_note(
        f"In plain terms: on a typical day the forecast was about {metrics['mae']:.2f} inches "
        f"away from what actually fell, and it tended to forecast "
        f"{'too much' if metrics['bias'] > 0 else 'too little'} rain by "
        f"{abs(metrics['bias']):.2f} inches on average. Hover over a score for its meaning."
    )

    st.markdown("##### Error by rainfall intensity")
    intensity_df = inference.rainfall_intensity_performance(
        result.backtest_actual, result.backtest_ensemble
    )
    ui.table(intensity_df)
    ui.reading_note(
        "Days are grouped by how much rain actually fell. N is the number of days in each "
        "group. Errors are usually small on dry days and larger on heavy-rain days."
    )


def _render_day_table(result):
    ui.answers(
        "What exactly did the model forecast for each day, next to what actually fell?",
        "One row per day. Compare the Actual column with the Ensemble column. You can sort by "
        "clicking a column header and download everything as a CSV.",
    )
    table = _history_frame(result).reset_index()
    table["Date"] = table["Date"].dt.date
    ui.table(table, height=420)
    st.download_button(
        "Download these results as a CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="forecast_results.csv",
        mime="text/csv",
    )


def _render_results(
    clean_df: pd.DataFrame, result: inference.InferenceResult, artifacts, filename: str
):
    import nav

    top_l, top_r = st.columns([4, 1])
    top_l.success(
        f"Loaded {len(clean_df)} days of data from {filename}, from "
        f"{clean_df['DATE'].iloc[0].date()} to {clean_df['DATE'].iloc[-1].date()}."
    )
    top_r.button("Upload a different file", on_click=_clear_forecast_state, width="stretch")

    gap_note = inference.gap_summary(clean_df)
    if gap_note:
        st.markdown(f'<div class="note-box">{gap_note}</div>', unsafe_allow_html=True)

    _render_headline(result, artifacts)

    views = []
    if result.forecast_7day is not None and not result.forecast_7day.empty:
        views.append("7-day outlook")
    has_history = len(result.backtest_dates) > 0
    if has_history:
        views += ["How it did on your history", "Day-by-day table"]

    if views:
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        ui.section_title("Explore the details")
        view = ui.switcher("Detail view", views, key="fc_view")
        if view == "7-day outlook":
            _render_seven_day(result.forecast_7day)
        elif view == "How it did on your history":
            _render_history(result)
        else:
            _render_day_table(result)

    if not has_history:
        st.markdown(
            '<div class="note-box">The file has exactly enough days for one forecast, so '
            "there is no earlier stretch of data left to check the model against. Upload a "
            "longer file to also see how the model performs on days you already know the "
            "outcome for.</div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    n_l, n_r = st.columns([3, 1])
    n_l.markdown(
        "**Next step:** see a full, plain-language report of how reliable the model was on "
        "your file, including how well it warns of rainy days."
    )
    if n_r.button("Check how reliable it is", type="primary", width="stretch"):
        st.switch_page(nav.PERFORMANCE)


# Page


def render():
    page_header(
        eyebrow="Run The Model",
        title="Upload Precipitation Data And Get A Forecast",
        dek=(
            "Upload a daily precipitation CSV and the site will run the saved LSTM plus "
            "XGBoost ensemble on it. The model is loaded from disk exactly as it was saved "
            "after training. Nothing is retrained or refit here."
        ),
    )

    missing = inference.missing_artifacts()
    if missing:
        st.markdown(
            f"""
<div class="note-box critical">
<b>The saved model files needed for this page are not available.</b><br>
Missing: {"; ".join(missing)}.<br><br>
This page calls a model that must already be trained and saved by the project
pipeline; it cannot train one itself. Run the training notebook
(LSTM_XGBoost_Ensemble_Precipitation_STATIC.ipynb) so that it writes the
models/{inference.ACTIVE_MODEL_NAME} artifacts, then reload this page.
</div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Reuse results from earlier in the session.
    if STATE_RESULT in st.session_state and STATE_CLEAN_DF in st.session_state:
        ui.stepper(STEPS, 1)
        try:
            artifacts = state.get_artifacts()
        except Exception as exc:
            st.markdown(f'<div class="note-box critical">{exc}</div>', unsafe_allow_html=True)
            return
        _render_results(
            st.session_state[STATE_CLEAN_DF],
            st.session_state[STATE_RESULT],
            artifacts,
            st.session_state.get(STATE_FILENAME, "your file"),
        )
        return

    ui.stepper(STEPS, 0)
    window = state.window_size()

    left, right = st.columns([2, 1], gap="large")
    with right:
        st.markdown(
            f"""
<div class="app-card">
<h3>File format</h3>
<p>Two columns: <b>DATE</b> and <b>PRCP</b> (precipitation in inches). One row per
day, in order, no repeated or skipped days.</p>
<p>At least {window} consecutive days are required, since every
forecast looks back over that many prior days.</p>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download a sample CSV",
            data=sample_csv_bytes(),
            file_name="sample_precipitation.csv",
            mime="text/csv",
            width="stretch",
        )

    with left:
        uploaded = st.file_uploader(
            "Upload a precipitation CSV",
            type=["csv"],
            help="Drag your file onto the box, or click Browse files to pick it.",
        )
        if uploaded is None:
            st.info(
                "Upload a file to see a forecast. Your file stays in this session only and "
                "is not stored."
            )
            if not state.artifacts_ready():
                st.caption(
                    "The forecasting model is getting ready in the background. This "
                    "takes a few seconds the first time the site is opened."
                )
            return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        _fix_hint(
            f"The file could not be read as a CSV. Check that it is a plain comma "
            f"separated file and try again. Details: {exc}"
        )
        return

    try:
        clean_df = inference.validate_and_prepare(raw_df, window)
    except inference.UploadValidationError as exc:
        _fix_hint(str(exc))
        return

    with st.spinner("Running the forecast on your file. The first run can take up to 20 seconds."):
        try:
            artifacts = state.get_artifacts()
        except Exception as exc:
            st.markdown(f'<div class="note-box critical">{exc}</div>', unsafe_allow_html=True)
            return
        result = inference.run_inference(clean_df, artifacts)

    st.session_state[STATE_CLEAN_DF] = clean_df
    st.session_state[STATE_RESULT] = result
    st.session_state[STATE_FILENAME] = uploaded.name
    st.rerun()  # redraw from session state so the step indicator advances
