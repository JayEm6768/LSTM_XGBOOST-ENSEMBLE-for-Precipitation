"""Performance page.

Metrics are computed from the file uploaded on the Forecast page (walk-forward
backtest). The recorded training-time results are shown in a separate section.
A summary sits at the top and a switcher below it renders one section at a time.
"""

import html

import numpy as np
import pandas as pd
import streamlit as st

import charts
import inference
import state
import ui
from theme import PALETTE, page_header
from view_forecast import RANGES, STATE_CLEAN_DF, STATE_FILENAME, STATE_RESULT

SECTIONS_LIVE = [
    "Overview",
    "Accuracy",
    "Ensemble value",
    "Rain warnings",
    "By rain intensity",
    "Cost",
    "Training reference",
]
SECTIONS_NO_UPLOAD = ["Cost", "Training reference"]


def _mape_text(value: float) -> str:
    return "not available" if np.isnan(value) else f"{value:.1f}%"


def _model_card(name: str, color: str, metrics: dict) -> str:
    return f"""
<div class="app-card">
<span class="badge" style="border-color:{color};color:{color};">
<span class="swatch-dot" style="background:{color};"></span>{name}</span>
<div style="margin-top:14px; display:grid; grid-template-columns: 1fr 1fr; gap:10px 18px;">
  <div><div class="eyebrow" style="margin-bottom:2px;">RMSE (in)</div><div style="font-family:'IBM Plex Mono',monospace; font-size:20px;">{metrics["rmse"]:.3f}</div></div>
  <div><div class="eyebrow" style="margin-bottom:2px;">MAE (in)</div><div style="font-family:'IBM Plex Mono',monospace; font-size:20px;">{metrics["mae"]:.3f}</div></div>
  <div><div class="eyebrow" style="margin-bottom:2px;">MAPE</div><div style="font-family:'IBM Plex Mono',monospace; font-size:20px;">{_mape_text(metrics["mape"])}</div></div>
  <div><div class="eyebrow" style="margin-bottom:2px;">R2</div><div style="font-family:'IBM Plex Mono',monospace; font-size:20px;">{metrics["r2"]:.3f}</div></div>
  <div><div class="eyebrow" style="margin-bottom:2px;">Bias (in)</div><div style="font-family:'IBM Plex Mono',monospace; font-size:20px;">{metrics["bias"]:+.3f}</div></div>
</div>
</div>
"""


# Page


def render():
    page_header(
        eyebrow="Evaluation",
        title="Model Performance On Your Uploaded Data",
        dek=(
            "These numbers are computed live from the file you uploaded on the Forecast page, "
            "using a walk forward check over your own history. They are not read from a fixed "
            "file and are not the training time scorecard."
        ),
    )

    result = st.session_state.get(STATE_RESULT)
    has_backtest = (
        result is not None
        and getattr(result, "backtest_actual", None) is not None
        and len(result.backtest_actual) > 0
    )

    if not has_backtest:
        _render_empty_state()
        section = ui.switcher("Section", SECTIONS_NO_UPLOAD, key="perf_section_empty")
        if section == "Cost":
            _render_cost_benefit(None)
        else:
            _render_reference_scorecard()
        return

    clean_df = st.session_state.get(STATE_CLEAN_DF)
    prcp = (
        clean_df["PRCP"].to_numpy(dtype=float)
        if clean_df is not None and "PRCP" in clean_df
        else None
    )
    with st.spinner("Scoring the forecasts against your file."):
        perf = state.compute_performance(
            result.backtest_actual,
            result.backtest_lstm,
            result.backtest_xgb,
            result.backtest_ensemble,
            prcp,
            state.window_size(),
        )

    _render_summary(result, perf)

    section = ui.switcher("Section", SECTIONS_LIVE, key="perf_section")
    st.markdown('<hr class="divider" style="margin-top:6px;">', unsafe_allow_html=True)

    actual = result.backtest_actual
    preds = {
        "LSTM": result.backtest_lstm,
        "XGBoost": result.backtest_xgb,
        "Ensemble": result.backtest_ensemble,
    }
    metrics = perf["metrics"]

    if section == "Overview":
        _render_overview(metrics)
    elif section == "Accuracy":
        _render_accuracy_charts(actual, preds, metrics)
        _render_agreement_charts(result, actual, preds, metrics)
    elif section == "Ensemble value":
        _render_ensemble_metrics(actual, preds, perf)
    elif section == "Rain warnings":
        _render_event_charts(perf["events"])
    elif section == "By rain intensity":
        _render_regime_charts(perf["intensity"])
    elif section == "Cost":
        _render_cost_benefit(result)
    else:
        _render_reference_scorecard()


def _render_empty_state():
    import nav

    st.markdown(
        """
<div class="note-box">
Performance on this page is computed from the file you upload on the Forecast page, not from a
fixed reference file. Once you upload a file there that is long enough to hold out an earlier
stretch of days for comparison, real per model metrics will appear here automatically.
<br><br>
Go to the Forecast section, upload a precipitation CSV, and return here. Until then you can
still look at the recorded training results and the cost analysis below.
</div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Go to Forecast and upload a file", type="primary"):
        st.switch_page(nav.FORECAST)


def _render_summary(result, perf):
    """Three summary tiles: typical error, wet/dry discrimination, ensemble vs best model."""
    m = perf["metrics"]["Ensemble"]
    ev = perf["events"]["Ensemble"]
    auc_row = ev[ev["Threshold (in)"] == 0.0]
    auc = float(auc_row["AUC"].iloc[0]) if not auc_row.empty else float("nan")
    gain = perf["gain"]
    wins = int((gain["Ensemble beats it"] == "yes").sum())
    total = int((gain["Ensemble beats it"] != "").sum())

    auc_text = (
        f"Given one rainy and one dry day, the forecast gives the rainy day the higher number "
        f"{auc * 100:.0f}% of the time. 50% would be a coin toss."
        if np.isfinite(auc)
        else "Your file needs both wet and dry days to score this."
    )
    tiles = [
        (
            "Typical miss (MAE)",
            f"{m['mae']:.2f} in",
            f"On a typical day the ensemble forecast was about {m['mae']:.2f} inches away from the "
            "rain that actually fell.",
        ),
        (
            "Telling wet from dry days (AUC)",
            "n/a" if not np.isfinite(auc) else f"{auc:.2f}",
            auc_text,
        ),
        (
            "Is blending worth it?",
            f"{wins} of {total}",
            f"The blended forecast beat the better single model on {wins} of {total} accuracy "
            "measures. See Ensemble value for the detail.",
        ),
    ]
    cards = "".join(
        f'<div class="summary-tile"><div class="k">{html.escape(k)}</div>'
        f'<div class="v">{html.escape(v)}</div><div class="s">{html.escape(s)}</div></div>'
        for k, v, s in tiles
    )
    st.markdown(f'<div class="summary-grid">{cards}</div>', unsafe_allow_html=True)
    fname = st.session_state.get(STATE_FILENAME, "your file")
    st.caption(
        f"Computed over {len(result.backtest_actual)} day(s) of walk forward comparison from "
        f"{fname}. Pick a section below for the full detail behind each number."
    )


def _render_overview(metrics):
    ui.answers(
        "How do the three forecasts compare at a glance?",
        "Each card shows one model's scores. For RMSE, MAE and MAPE lower is better; for R2 "
        "higher is better; Bias near zero is best. Hover over any score elsewhere on the site "
        "for its meaning, or see Help & Glossary.",
    )
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(_model_card("LSTM", PALETTE["lstm"], metrics["LSTM"]), unsafe_allow_html=True)
    with c2:
        st.markdown(
            _model_card("XGBoost", PALETTE["xgb"], metrics["XGBoost"]), unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            _model_card("Ensemble", PALETTE["ensemble"], metrics["Ensemble"]),
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<div class="app-card">
<h3>Where to go next</h3>
<ul>
<li><b>Accuracy</b>: how far off the forecasts were, and whether they follow the real ups and downs of rainfall.</li>
<li><b>Ensemble value</b>: whether blending the two models beats using either one alone, or a forecast that needs no model.</li>
<li><b>Rain warnings</b>: how well the forecast flags rainy days.</li>
<li><b>By rain intensity</b>: how accurate it is on dry, light, moderate and heavy rain days.</li>
<li><b>Cost</b>: what the extra accuracy cost in training time.</li>
<li><b>Training reference</b>: the official results recorded when the model was trained.</li>
</ul>
</div>
        """,
        unsafe_allow_html=True,
    )


# Sections


def _render_ensemble_metrics(actual, preds, perf):
    """Ensemble vs its components, skill vs reference forecasts, and KGE breakdown."""
    ui.answers(
        "Is blending the two models better than using one of them, or no model at all?",
        "In the first table, 'yes' means the blend beat the better single model on that "
        "measure. In the skill chart, bars above zero mean the model beats that simple forecast.",
    )
    st.subheader("Is the ensemble worth it?")
    st.markdown(
        '<p class="dek">A weighted blend of two forecasts always lands between them, so the fair '
        "test is whether it beats the <i>better</i> of its two components, metric by metric. "
        "Winning on some and losing on others is the normal result and is worth seeing.</p>",
        unsafe_allow_html=True,
    )
    gain = perf["gain"]
    ui.table(gain.round(4))

    wins = (gain["Ensemble beats it"] == "yes").sum()
    total = (gain["Ensemble beats it"] != "").sum()
    st.caption(
        f"On this file the ensemble beats the better component on {wins} of {total} metrics. "
        "Its forecast spread sits between the two components by construction."
    )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.subheader("Against forecasts that need no model")
    st.markdown(
        '<p class="dek">Skill is one minus the model error divided by the reference error. Zero '
        "means the model did exactly as well as that reference; below zero means worse. "
        "Persistence repeats yesterday, climatology uses the average of the history before the "
        "scored period, and the zero forecast assumes it never rains, which on a mostly dry "
        "record is a surprisingly hard baseline to beat on MAE.</p>",
        unsafe_allow_html=True,
    )
    refs = perf["refs"]
    if not refs:
        st.caption("Reference forecasts could not be built from this file.")
    else:
        rows = []
        for model, p in preds.items():
            row = {"Model": model}
            for name, ref in refs.items():
                row[name] = inference.skill_score(actual, p, ref, "mse")
            rows.append(row)
        skill = pd.DataFrame(rows)
        st.altair_chart(charts.skill_score_chart(skill), width="content")
        ui.chart_note("skill_score_chart")
        ui.table(skill.round(4))
        ui.reading_note(
            "Each number is a skill score: 0 means no better than that simple "
            "forecast, positive is better, negative is worse."
        )

        ref_err = pd.DataFrame(
            [
                {
                    "Reference forecast": n,
                    "RMSE": float(np.sqrt(np.mean((np.asarray(actual) - r) ** 2))),
                    "MAE": float(np.mean(np.abs(np.asarray(actual) - r))),
                }
                for n, r in refs.items()
            ]
        )
        with st.expander("Error of each reference forecast"):
            ui.table(ref_err.round(4))

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.subheader("Where the error comes from")
    st.markdown(
        '<p class="dek">The Kling Gupta score, standard in hydrology, splits performance into '
        "three things that fail independently: whether the forecast moves with the observations "
        "at all, whether its average level is right, and whether it varies as much as reality "
        "does. All three are ideally 1. A forecast can sit at the right level while barely "
        "varying, and no single error number reveals that.</p>",
        unsafe_allow_html=True,
    )
    parts = perf["kge"]
    st.altair_chart(charts.kge_components(parts), width="content")
    ui.chart_note("kge_components")

    summary_rows = [
        {
            "Model": m,
            "KGE": parts[m]["kge"],
            "Willmott d": perf["willmott"][m],
            "MASE": perf["mase"][m],
        }
        for m in preds
    ]
    ui.table(pd.DataFrame(summary_rows).round(4))
    st.caption(
        "KGE of 1 is perfect and below about -0.41 is worse than simply using the average of the "
        "observations. Willmott's d runs 0 to 1 and, unlike R squared, never goes negative. MASE "
        "below 1 beats a naive one step forecast on the same series."
    )


def _render_accuracy_charts(actual, preds, metrics):
    ui.answers(
        "How far off were the forecasts, and do they follow the real ups and downs of rain?",
        "In the bar charts, compare bar lengths between models: for RMSE, MAE and MAPE shorter "
        "is better, for R2 longer is better. Further down, dots close to the dashed diagonal "
        "line mean accurate forecasts.",
    )
    st.subheader("The four headline metrics")
    st.markdown(
        '<p class="dek">Each bar starts at zero, so the differences in length are the real '
        "differences. RMSE punishes large misses hardest, MAE treats every miss in proportion, "
        "MAPE expresses error relative to how much rain actually fell, and R squared compares the "
        "forecast against simply predicting the average every day.</p>",
        unsafe_allow_html=True,
    )

    for row in ([("RMSE", "rmse"), ("MAE", "mae")], [("MAPE (%)", "mape"), ("R2", "r2")]):
        cols = st.columns(2, gap="medium")
        for col, (label, key) in zip(cols, row, strict=True):
            values = {m: metrics[m][key] for m in charts.MODEL_ORDER}
            if all(np.isnan(v) for v in values.values()):
                col.caption(f"{label} is not available for this file.")
                continue
            col.altair_chart(charts.metric_comparison(values, label), width="stretch")
    ui.chart_note("metric_comparison")

    if not np.isnan(metrics["Ensemble"]["r2"]) and metrics["Ensemble"]["r2"] < 0:
        st.markdown(
            '<div class="note-box">A negative R squared means the forecast scored worse than '
            "predicting the average of this period every single day. On a strongly zero inflated "
            "series like daily rainfall that is common and expected, and it is why the charts "
            "below matter: they show what the forecast does get right.</div>",
            unsafe_allow_html=True,
        )


def _render_agreement_charts(result, actual, preds, metrics):
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.subheader("How closely the forecast follows what happened")

    st.markdown(
        '<p class="dek">Each dot is one day. A forecast that tracks the weather scatters along '
        "the dashed one to one line; a forecast that has settled near a single value forms a flat "
        "horizontal band no matter how good its error score is.</p>",
        unsafe_allow_html=True,
    )
    st.altair_chart(charts.predicted_vs_actual(actual, preds), width="stretch")
    ui.chart_note("predicted_vs_actual")

    st.markdown("##### Forecast spread against observed spread")
    st.markdown(
        '<p class="dek">A forecast cannot be informative about variation it never produces. The '
        "red line is how much the actual rainfall varied over your file.</p>",
        unsafe_allow_html=True,
    )
    pred_sds = {m: metrics[m]["pred_sd"] for m in charts.MODEL_ORDER}
    observed_sd = float(metrics["Ensemble"]["actual_sd"])
    st.altair_chart(charts.spread_comparison(pred_sds, observed_sd), width="stretch")
    ui.chart_note("spread_comparison")
    ratio = pred_sds["Ensemble"] / observed_sd * 100 if observed_sd else float("nan")
    st.caption(
        f"The ensemble forecast varies by {pred_sds['Ensemble']:.3f} against an observed "
        f"{observed_sd:.3f}, about {ratio:.1f}% as much."
    )

    st.markdown("##### Day by day")
    dates = pd.to_datetime(np.asarray(result.backtest_dates))
    span = (
        st.segmented_control(
            "Period shown",
            list(RANGES),
            default="Last 12 months",
            key="perf_range",
        )
        or "Last 12 months"
    )
    days = RANGES[span]
    mask = (
        np.ones(len(dates), bool)
        if days is None
        else np.asarray(dates > dates.max() - pd.Timedelta(days=days))
    )
    st.altair_chart(
        charts.forecast_vs_actual_series(
            dates[mask],
            np.asarray(actual, float)[mask],
            {m: np.asarray(p, float)[mask] for m, p in preds.items()},
        ),
        width="stretch",
    )
    ui.chart_note("forecast_vs_actual_series")
    ui.reading_note(
        f"Showing {int(mask.sum()):,} of {len(dates):,} days. Every other number on "
        "this page uses all of them."
    )

    st.markdown("##### Residual distribution")
    st.markdown(
        '<p class="dek">Forecast minus observed. Mass to the left of zero means the model '
        "under-predicted; to the right, over-predicted. The axis is clipped so the bulk of the "
        "days stay readable.</p>",
        unsafe_allow_html=True,
    )
    clip = 20.0
    n_clipped = int(
        sum(
            np.sum(np.abs(np.asarray(p, float) - np.asarray(actual, float)) > clip)
            for p in preds.values()
        )
    )
    st.altair_chart(charts.residual_histogram(actual, preds, clip=clip), width="stretch")
    ui.chart_note("residual_histogram")
    if n_clipped:
        st.caption(
            f"{n_clipped} residual(s) across the three models fall outside +/-{clip:.0f} and are "
            "shown at the edge, almost always large storm days the models under-predicted."
        )

    shape = pd.DataFrame(
        [
            {
                "Model": m,
                "Bias": round(metrics[m]["bias"], 4),
                "Residual sd": round(metrics[m]["residual_std"], 4),
                "Skew": round(metrics[m]["residual_skew"], 4),
                "Kurtosis": round(metrics[m]["residual_kurtosis"], 4),
                "Pearson r": round(metrics[m]["pearson_r"], 4),
                "Explained variance": round(metrics[m]["explained_variance"], 4),
            }
            for m in charts.MODEL_ORDER
        ]
    )
    st.markdown("##### Error shape and correlation")
    ui.table(shape)
    st.caption(
        "Bias is the average signed error, so a negative value means the forecast runs low. "
        "Strong negative skew means the misses that do happen are large under-predictions. "
        "Pearson r measures whether the forecast moves with the observations at all, "
        "independently of how far off it is."
    )


def _render_regime_charts(tables):
    ui.answers(
        "Is the model as accurate on heavy-rain days as on dry days?",
        "Days are grouped by how much rain actually fell. Shorter bars mean smaller errors. "
        "N in the tables is how many days fell in each group.",
    )
    st.subheader("Error by rainfall intensity")
    st.markdown(
        '<p class="dek">Overall error is dominated by whichever band holds the most days, '
        "usually dry ones. Splitting by how much rain actually fell shows which model is stronger "
        "in which regime.</p>",
        unsafe_allow_html=True,
    )
    st.altair_chart(charts.intensity_bars(tables, value="MAE"), width="content")
    ui.chart_note("intensity_bars")

    tab_lstm, tab_xgb, tab_ensemble = st.tabs(["LSTM", "XGBoost", "Ensemble"])
    for tab, name in zip((tab_lstm, tab_xgb, tab_ensemble), charts.MODEL_ORDER, strict=True):
        with tab:
            ui.table(tables[name])


def _render_event_charts(tables):
    ui.answers(
        "If you used the forecast as a rain warning, how often would it be right?",
        "AUC: 0.5 is a coin toss and 1 is perfect, so higher lines are better. The tables count "
        "hits, misses and false alarms at each rainfall threshold.",
    )
    st.subheader("Treating the forecast as a rain warning")
    st.markdown(
        '<p class="dek">RMSE, MAE and MAPE all score how far off the amount was. None of them '
        "says whether the forecast put the wetter days in the right order, which is what matters "
        "for deciding whether to expect rain. These scores do. AUC is the clearest: 0.5 is a coin "
        "toss, and it cannot be improved by simply shifting every forecast up or down.</p>",
        unsafe_allow_html=True,
    )
    usable = {k: v for k, v in tables.items() if v["AUC"].notna().any()}
    if not usable:
        st.markdown(
            '<div class="note-box">Your file does not contain both wet and dry days at these '
            "thresholds, so detection scores cannot be computed from it.</div>",
            unsafe_allow_html=True,
        )
        return

    c1, c2 = st.columns(2, gap="medium")
    c1.altair_chart(charts.event_detection_chart(usable, "AUC"), width="stretch")
    c2.altair_chart(charts.event_detection_chart(usable, "CSI"), width="stretch")
    ui.chart_note("event_detection")
    st.caption(
        "POD is the share of wet days correctly flagged, FAR the share of warnings that were "
        "wrong, CSI a combined score, and HSS the improvement over chance. Full numbers below."
    )
    tab_lstm, tab_xgb, tab_ensemble = st.tabs(["LSTM", "XGBoost", "Ensemble"])
    for tab, name in zip((tab_lstm, tab_xgb, tab_ensemble), charts.MODEL_ORDER, strict=True):
        with tab:
            ui.table(tables[name].round(4))


def _cost_tiles(xgb_seconds: float, delta_t: float):
    """Training time of XGBoost alone, the ensemble, and the difference (delta T).

    Delta T equals the LSTM training time, but it is labelled as the ensemble's
    extra cost because the metric compares the ensemble with XGBoost alone.
    """
    ens_seconds = xgb_seconds + delta_t
    c1, c2, c3 = st.columns(3)
    c1.metric("XGBoost alone", f"{xgb_seconds:,.1f} s", help="The cheaper fallback option.")
    c2.metric("Ensemble", f"{ens_seconds:,.1f} s", help="Both models trained.")
    c3.metric(
        "Extra cost of the ensemble",
        f"{delta_t:,.1f} s",
        help="This is the delta T in the formula. It equals the LSTM's training time, "
        "because the LSTM is the only thing the ensemble adds on top of XGBoost.",
    )


def _verdict(rows, by_band):
    """Verdict text derived from the sign of each accuracy gain."""
    overall = {r["Measure"]: r["Accuracy gained"] for r in rows}
    good = [m for m, v in overall.items() if v > 0]
    bad = [m for m, v in overall.items() if v <= 0]
    lines = []
    if good and not bad:
        lines.append(
            f"**Everyday forecasting: worth the cost.** The ensemble beats XGBoost alone "
            f"on {', '.join(good)}."
        )
    elif good:
        lines.append(
            f"**Everyday forecasting: mixed.** The ensemble wins on {', '.join(good)} "
            f"and loses on {', '.join(bad)}."
        )
    else:
        lines.append(
            "**Everyday forecasting: not worth the cost.** XGBoost alone is as accurate "
            "or better on every headline measure."
        )

    heavy = [(k, v) for k, v in by_band.items() if k.lower().startswith("heavy")]
    if heavy:
        label, v = heavy[0]
        if v > 0:
            lines.append(
                f"**Heavy rain: worth the cost.** The ensemble is also better on "
                f"{label}, by {v:.4f} in."
            )
        else:
            lines.append(
                f"**Heavy rain: not worth the cost.** On {label} the ensemble is "
                f"{abs(v):.4f} in *worse* than XGBoost alone, so for a warning system "
                f"the extra training time buys a less accurate forecast."
            )
    for line in lines:
        st.markdown(line)


def _cost_table(rows):
    df = pd.DataFrame(rows)
    df["Accuracy gained"] = df["Accuracy gained"].round(4)
    df["Cost effectiveness"] = df["Cost effectiveness"].map(
        lambda v: f"{v:.6f}" if np.isfinite(v) else "n/a"
    )
    ui.table(df)


def _render_live_cost(result, cb):
    """Cost effectiveness measured on the file the user uploaded."""
    if (
        result is None
        or getattr(result, "backtest_actual", None) is None
        or len(result.backtest_actual) == 0
    ):
        st.markdown(
            '<div class="note-box">Upload a precipitation CSV on the Forecast page and this tab '
            "will show the same analysis measured on your own data, so you can compare it against "
            "what was recorded when the model was trained.</div>",
            unsafe_allow_html=True,
        )
        return None

    actual = result.backtest_actual
    m_xgb = inference.evaluate_all(actual, result.backtest_xgb)
    m_ens = inference.evaluate_all(actual, result.backtest_ensemble)
    rows = inference.cost_effectiveness(m_xgb, m_ens, cb["delta_t"])
    bands = inference.band_benefit(
        inference.rainfall_intensity_performance(actual, result.backtest_xgb),
        inference.rainfall_intensity_performance(actual, result.backtest_ensemble),
    )

    _cost_tiles(cb["xgb_train_seconds"], cb["delta_t"])
    st.caption(
        f"Measured over {len(actual):,} day(s) from your file. The training times above are the "
        "same as the other tab, because nothing is retrained here."
    )
    if rows:
        _cost_table(rows)
    if bands:
        st.altair_chart(
            charts.cost_effectiveness_chart(bands, "your uploaded data"), width="stretch"
        )
        ui.chart_note("cost_effectiveness_chart")
    _verdict(rows, bands)

    lp, xp = result.lstm_predict_seconds, result.xgb_predict_seconds
    if np.isfinite(lp) and np.isfinite(xp):
        st.caption(
            f"Running the models over your file took {lp + xp:.2f} s in total "
            f"(LSTM {lp:.2f} s, XGBoost {xp:.3f} s), about "
            f"{(lp + xp) / max(len(actual), 1) * 1000:.3f} ms per day forecast. Prediction is the "
            "only cost this site measures directly; the training figures are read from the saved "
            "model."
        )
    return rows


def _render_recorded_cost(cb):
    """Cost effectiveness as recorded when the model was trained."""
    rows = [
        {
            "Measure": label,
            "Accuracy gained": float(v),
            "Cost effectiveness": float(v) / cb["delta_t"] if cb["delta_t"] else float("nan"),
        }
        for key, label in (("rmse", "RMSE"), ("mae", "MAE"), ("mape", "MAPE (%)"))
        if (v := cb["overall"].get(key)) is not None
    ]
    _cost_tiles(cb["xgb_train_seconds"], cb["delta_t"])
    st.caption(
        f"Recorded on the held out test set when this model was trained, read from "
        f"models/{inference.ACTIVE_MODEL_NAME}/metadata.json. Nothing here reflects "
        "uploaded data.",
    )
    if rows:
        _cost_table(rows)
    if cb["by_band"]:
        st.altair_chart(
            charts.cost_effectiveness_chart(cb["by_band"], "training test set"), width="stretch"
        )
        ui.chart_note("cost_effectiveness_chart")
    _verdict(rows, cb["by_band"])
    if cb.get("total_pipeline_seconds"):
        st.caption(
            f"The whole pipeline, including the hyperparameter search, took "
            f"{cb['total_pipeline_seconds'] / 60:,.0f} minutes end to end."
        )
    return rows


def _render_cost_benefit(result):
    """Cost-benefit section (objective 1.3.1.1.5), on uploaded data and at training time."""
    ui.answers(
        "Was the extra training time for the LSTM worth the accuracy it adds?",
        "Positive 'Accuracy gained' and 'Cost effectiveness' mean the ensemble earned back its "
        "extra cost. Green bars earn it back, red bars do not. The verdict lines spell it out.",
    )
    st.subheader("What the accuracy cost")

    try:
        summary = state.get_training_summary()
    except Exception as exc:
        st.caption(f"The saved model could not be read, so cost cannot be shown. {exc}")
        return
    cb = summary.get("cost_benefit")
    if not cb:
        st.markdown(
            '<div class="note-box">This model directory has no recorded cost and benefit '
            "measurement, so this section cannot be shown. Load a model trained by a notebook "
            "that records it.</div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        '<p class="dek">You could skip the LSTM and use XGBoost on its own, which trains far '
        "faster. This section asks what the extra training time buys. The two tabs use the same "
        "training cost, because the model is not retrained here, so any difference between them "
        "comes from how much accuracy the ensemble gains on that particular data.</p>",
        unsafe_allow_html=True,
    )

    tab_live, tab_trained = st.tabs(["On your uploaded data", "When the model was trained"])
    with tab_live:
        live_rows = _render_live_cost(result, cb)
    with tab_trained:
        rec_rows = _render_recorded_cost(cb)

    if live_rows and rec_rows:
        live = {r["Measure"]: r["Accuracy gained"] for r in live_rows}
        rec = {r["Measure"]: r["Accuracy gained"] for r in rec_rows}
        shared = [m for m in live if m in rec]
        if shared:
            parts = []
            for m in shared:
                d = live[m] - rec[m]
                parts.append(f"{m} {'more' if d > 0 else 'less'} by {abs(d):.4f}")
            st.caption(
                "Compared with the training test set, the ensemble is worth "
                + ", ".join(parts)
                + " on your uploaded file. A large difference means your data behaves differently "
                "from the data the model was tested on."
            )

    st.caption(
        "Cost effectiveness is (error of XGBoost alone - error of the ensemble) divided by the "
        "extra training time, as defined in section 2.5.1. Above zero the ensemble earns back its "
        "extra cost; zero or below it does not."
    )


def _render_reference_scorecard():
    """Recorded test-set results from the active model's metadata.json."""
    ui.answers(
        "How did the model score in the official test when it was trained?",
        "These are the thesis results, measured on data the model never saw during training. "
        "They do not change with your upload. Compare them with your own file's results in the "
        "other sections.",
    )
    st.subheader("Training time reference scorecard")
    try:
        summary = state.get_training_summary()
        artifacts_metadata = state.get_metadata()
    except Exception as exc:
        st.markdown(
            f'<div class="note-box critical">Could not read the recorded training metrics: '
            f"{exc}</div>",
            unsafe_allow_html=True,
        )
        return

    scored = summary.get("n_scored_days")
    st.markdown(
        '<p class="dek">Measured on the held out test set when this model was trained, read '
        f"directly from <code>models/{inference.ACTIVE_MODEL_NAME}/metadata.json</code>"
        + (f" over {scored:,} scored days" if scored else "")
        + ". Nothing here reflects data uploaded to this site.</p>",
        unsafe_allow_html=True,
    )

    ev = summary["evaluation"]
    if ev:
        rows = []
        for key, label in (("lstm", "LSTM"), ("xgboost", "XGBoost"), ("ensemble", "Ensemble")):
            m = ev.get(key)
            if not m:
                continue
            rows.append(
                {
                    "Model": label,
                    "RMSE": round(float(m["rmse"]), 4),
                    "MAE": round(float(m["mae"]), 4),
                    "MAPE (%)": round(float(m["mape"]), 2),
                    "R2": round(float(m["r2"]), 4),
                    "Bias": round(float(m["bias"]), 4),
                }
            )
        base = summary.get("baseline") or {}
        if base.get("rmse"):
            rows.append(
                {
                    "Model": "Baseline (LSTM only)",
                    "RMSE": round(float(base["rmse"]), 4),
                    "MAE": round(float(base.get("mae", float("nan"))), 4),
                    "MAPE (%)": round(float(base.get("mape", float("nan"))), 2),
                    "R2": None,
                    "Bias": None,
                }
            )
        ui.table(pd.DataFrame(rows))

        if base.get("rmse") and "ensemble" in ev:
            gain = (float(base["rmse"]) - float(ev["ensemble"]["rmse"])) / float(base["rmse"]) * 100
            st.caption(
                f"Ensemble RMSE is {gain:.2f}% below the reproduced single model baseline "
                f"of {float(base['rmse']):.4f}."
            )

    st.markdown("##### How this model was configured")
    lc = summary["lstm_config"]
    ens = summary["ensemble"]
    pre = summary["preprocessing"]
    bullets = [
        f"**XGBoost:** {summary['xgb_description']}",
        f"**LSTM:** {lc.get('units_layer1', '?')} + {lc.get('units_layer2', '?')} units, "
        f"dropout {lc.get('dropout', '?')}, {lc.get('epochs', '?')} epochs, "
        f"{lc.get('window_size', '?')} day lookback",
        f"**Ensemble:** {ens.get('strategy', '?')} "
        f"(LSTM {float(ens.get('weight_lstm', float('nan'))):.4f}, "
        f"XGBoost {float(ens.get('weight_xgb', float('nan'))):.4f})",
        f"**Preprocessing:** Box-Cox lambda {float(pre.get('box_cox_lambda', float('nan'))):.4f}, "
        f"{pre.get('scaler_type', '?')}",
    ]
    search = summary.get("search")
    if search:
        sel = search.get("selected", {})
        bullets.append(
            f"**Hyperparameters:** selected by {search.get('technique', 'a search')} "
            f"over {search.get('n_fits', '?')} fits, scored on "
            f"{search.get('criterion', 'a validation holdout')} - not hand set"
        )
        bullets.append("**Selected values:** " + ", ".join(f"{k} {sel[k]}" for k in sorted(sel)))
    st.markdown("\n".join(f"- {b}" for b in bullets))

    # Only present in metadata from newer notebook runs.
    ed = artifacts_metadata.get("event_detection")
    if ed:
        st.markdown("##### Rain warning scores on the test set")
        tables = {
            name: pd.DataFrame(rows) for name, rows in ed.items() if name in charts.MODEL_ORDER
        }
        if tables:
            c1, c2 = st.columns(2, gap="medium")
            c1.altair_chart(charts.event_detection_chart(tables, "AUC"), width="stretch")
            c2.altair_chart(charts.event_detection_chart(tables, "CSI"), width="stretch")
            ui.chart_note("event_detection")
            st.caption(
                "Measured on the held out test set. AUC of 0.5 is chance; a model can score "
                "poorly on RMSE while still ordering wet days better than chance, and these "
                "scores are what reveal that."
            )

    rip = artifacts_metadata.get("rainfall_intensity_performance")
    if rip:
        st.markdown("##### Test-set error by rainfall intensity")
        tables = {
            label: pd.DataFrame(rip[key])
            for key, label in (("lstm", "LSTM"), ("xgboost", "XGBoost"), ("ensemble", "Ensemble"))
            if key in rip
        }
        if tables:
            st.altair_chart(charts.intensity_bars(tables, value="MAE"), width="content")
            ui.chart_note("intensity_bars")

    mh = summary.get("multi_horizon")
    if mh and mh.get("per_lead_results"):
        st.markdown("##### Forecast error by lead day")
        lead = pd.DataFrame(mh["per_lead_results"])
        st.altair_chart(charts.lead_day_chart(lead, "ENS RMSE"), width="stretch")
        ui.chart_note("lead_day_chart")
        st.caption(
            "Error is essentially flat from lead day 1 to lead day 7 and stays well below the "
            "persistence baseline, so a seven day figure is not much less accurate than a one "
            "day one -- but it is not more informative either. Note the train-mean constant "
            "line: on this series a single fixed number is a genuinely hard reference to beat "
            "on RMSE, which is what the negative R squared reflects. The study evaluates the "
            "one day forecast; the longer horizon is a practical extension."
        )
        keep = [
            c
            for c in (
                "Lead day",
                "XGB method",
                "ENS RMSE",
                "ENS MAE",
                "ENS R2",
                "ENS pred sd",
                "Persistence RMSE",
                "Train-mean RMSE",
            )
            if c in lead.columns
        ]
        ui.table(lead[keep].round(4))

    cost = summary.get("cost") or {}
    if cost:
        st.markdown("##### Time taken to build this model")
        ui.table(
            pd.DataFrame(
                [
                    {"Stage": k.replace("_", " "), "Seconds": round(float(v), 2)}
                    for k, v in cost.items()
                ]
            )
        )
