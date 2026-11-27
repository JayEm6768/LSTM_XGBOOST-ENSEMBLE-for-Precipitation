"""Altair chart builders.

All functions take precomputed values and return a chart; none of them run the
model. Bar charts are horizontal with the value printed on each bar, no text is
rotated (see _upright), and every chart has a matching entry in CHART_NOTES that
the pages show underneath it.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from theme import PALETTE

MODEL_ORDER = ["LSTM", "XGBoost", "Ensemble"]
MODEL_COLOURS = [PALETTE["lstm"], PALETTE["xgb"], PALETTE["ensemble"]]
_MODEL_SCALE = alt.Scale(domain=MODEL_ORDER, range=MODEL_COLOURS)

LOWER_IS_BETTER = {"RMSE", "MAE", "MAPE (%)", "Bias", "FAR"}

_REFERENCE = "#8a8a8a"
_BAR_STEP = 30  # px per model row
_FACET_WIDTH = 460

# Shown under each chart by ui.chart_note().

CHART_NOTES = {
    "metric_comparison": (
        "Each bar is one model and the number at its end is its score. "
        "<b>RMSE, MAE and MAPE: shorter is better</b> (smaller misses). "
        "<b>R2: longer is better</b>; 1 is perfect, 0 is no better than guessing the average "
        "every day, and a bar to the left of 0 means worse than that guess."
    ),
    "predicted_vs_actual": (
        "Each dot is one day. Left to right is the rain that actually fell; bottom to top is "
        "the rain the model forecast. <b>Dots on the dashed diagonal are perfect forecasts.</b> "
        "Dots below it are days the model forecast too little, above it too much. A flat band "
        "of dots near the bottom means the model forecasts almost the same amount every day."
    ),
    "spread_comparison": (
        "Each bar shows how much that model's daily forecast goes up and down (its standard "
        "deviation, in inches). The red dashed line is how much the real rainfall went up and "
        "down. <b>Closer to the red line is better.</b> A bar near zero means the model "
        "forecasts almost the same amount every day; a very short bar is a real result, not "
        "missing data."
    ),
    "forecast_vs_actual_series": (
        "The grey line is the rain that actually fell each day; the coloured lines are each "
        "model's forecast for that day. <b>The closer a coloured line follows the grey one, the "
        "better</b>, especially on the spikes, which are the rainy days."
    ),
    "residual_histogram": (
        "Each panel is one model. The bars count days by forecast minus actual rain. "
        "<b>A tall, narrow peak at 0 (the dark line) is best.</b> Bars left of 0 are days the "
        "model forecast too little rain; bars right of 0, too much."
    ),
    "skill_score_chart": (
        "Each panel compares the models against one simple forecast that needs no model. "
        "<b>Bars to the right of 0 mean the model beats it, and longer is better.</b> Bars to "
        "the left of 0 mean it does worse; exactly 0 means no better."
    ),
    "kge_components": (
        "Each panel is one part of the Kling-Gupta score, and the dashed line at 1 is ideal for "
        "all three. <b>Closer to 1 is better.</b> r: does the forecast rise and fall with real "
        "rain. beta: is the average amount right (below 1 means too little rain on average). "
        "gamma: does it vary as much as real rain (near 0 means an almost flat forecast)."
    ),
    "intensity_bars": (
        "Each panel is a group of days, by how much rain actually fell. Each bar is a model's "
        "typical miss (MAE, in inches) on those days. <b>Shorter is better.</b> Longer bars on "
        "heavy-rain days are expected, because the amounts involved are larger."
    ),
    "event_detection": (
        "Each line is one model. Left to right is the rain amount that counts as a rain event. "
        "<b>AUC: higher is better</b>; 1 is perfect and the red dashed line at 0.5 is a coin "
        "toss. <b>CSI: higher is better</b>, from 0 to 1; it is the share of rain events that "
        "the forecast got right, counting both misses and false alarms against it. If a "
        "model's line seems to be missing, it is hidden exactly behind another line with the "
        "same values."
    ),
    "cost_effectiveness_chart": (
        "Each bar is a group of days by rain amount. <b>Green bars, to the right of 0, mean the "
        "ensemble's extra training time bought better accuracy</b> on those days; longer is "
        "better. Red bars, to the left of 0, mean it bought worse accuracy."
    ),
    "lead_day_chart": (
        "Left to right is how many days ahead the forecast is. Bottom to top is the forecast "
        "error (RMSE). <b>Lower is better.</b> If the ensemble lines sit below the persistence "
        "and train-mean lines, the model beats those simple forecasts. Lines with almost "
        "identical values sit on top of each other."
    ),
    "seven_day": (
        "Each line is one model's forecast for the next seven days, in inches. "
        "<b>Use the green Ensemble line.</b> Higher means more rain expected on that day."
    ),
    "history": (
        "The grey line is the rain that actually fell; the coloured lines are the forecasts for "
        "the same days, in inches. <b>The closer the coloured lines follow the grey one, the "
        "better.</b>"
    ),
}


# Helpers


def _upright(chart):
    """Keep all text horizontal; the y-axis title goes above the axis."""
    return (
        chart.configure_axis(
            labelAngle=0, labelFontSize=12, titleFontSize=12, titleFontWeight="normal"
        )
        .configure_axisY(
            titleAngle=0, titleAlign="left", titleBaseline="bottom", titleX=0, titleY=-10
        )
        .configure_header(
            labelAngle=0,
            labelOrient="top",
            labelAnchor="start",
            labelAlign="left",
            labelFontSize=13,
            labelFontWeight="bold",
            labelPadding=18,
        )
        .configure_legend(orient="bottom", title=None, labelFontSize=12)
        .configure_title(anchor="start", fontSize=14, subtitleFontSize=12)
        .configure_view(stroke=None)
    )


def _label(v: float, fmt: str) -> str:
    return "n/a" if v is None or not np.isfinite(v) else format(v, fmt)


def _x_domain(values, extra=()):
    """Zero-based range with headroom on the right for the printed values."""
    vals = [float(v) for v in list(values) + list(extra) if v is not None and np.isfinite(v)]
    lo, hi = min(vals + [0.0]), max(vals + [0.0])
    span = (hi - lo) or 1.0
    return [lo - (0.04 * span if lo < 0 else 0), hi + 0.22 * span]


def _hbar_layers(value: str, domain, colour=None):
    """Bar, end tick and value label layers, without data so they also work in facets.

    The tick keeps near-zero bars visible. Labels for negative values are placed
    just right of zero so they don't sit on the axis labels.
    """
    color = colour or alt.Color("Model:N", scale=_MODEL_SCALE, legend=None)
    y = alt.Y(
        "Model:N",
        sort=MODEL_ORDER,
        title=None,
        axis=alt.Axis(labelFontSize=12, labelPadding=6, ticks=False, domain=False),
    )
    x = alt.X(
        f"{value}:Q",
        title=None,
        scale=alt.Scale(domain=domain, zero=True),
        axis=alt.Axis(tickCount=6),
    )
    tip = [alt.Tooltip("Model:N"), alt.Tooltip(f"{value}:Q", format=".4f")]
    bars = (
        alt.Chart()
        .mark_bar(height={"band": 0.7}, cornerRadiusEnd=3)
        .encode(y=y, x=x, color=color, tooltip=tip)
    )
    marker = alt.Chart().mark_tick(thickness=2, size=_BAR_STEP * 0.7).encode(y=y, x=x, color=color)
    text = (
        alt.Chart()
        .transform_calculate(label_x=f"max(datum['{value}'], 0)")
        .mark_text(align="left", baseline="middle", dx=6, fontSize=12, fontWeight="bold")
        .encode(
            y=y,
            x=alt.X("label_x:Q", scale=alt.Scale(domain=domain, zero=True)),
            text="label:N",
            color=color,
        )
    )
    zero = alt.Chart().mark_rule(color=_REFERENCE, size=1).encode(x=alt.datum(0.0))
    return [bars, marker, text, zero]


def _with_labels(df: pd.DataFrame, value: str, fmt: str) -> pd.DataFrame:
    df = df.copy()
    df["label"] = [_label(v, fmt) for v in df[value]]
    return df


# Bar charts


def metric_comparison(metrics_by_model: dict, metric: str) -> alt.Chart:
    """One metric for the three models. Bars start at zero so length differences are real."""
    fmt = ".1f" if "MAPE" in metric else ".3f"
    df = _with_labels(
        pd.DataFrame([{"Model": m, "value": float(v)} for m, v in metrics_by_model.items()]),
        "value",
        fmt,
    )
    direction = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
    layers = _hbar_layers("value", _x_domain(df["value"]))
    chart = alt.layer(*layers, data=df).properties(
        height={"step": _BAR_STEP},
        title=alt.TitleParams(metric, subtitle=direction),
    )
    return _upright(chart)


def spread_comparison(pred_sds: dict, observed_sd: float) -> alt.Chart:
    """Standard deviation of each model's forecast against that of the observations."""
    df = _with_labels(
        pd.DataFrame([{"Model": m, "sd": float(v)} for m, v in pred_sds.items()]), "sd", ".3f"
    )
    domain = _x_domain(df["sd"], extra=[observed_sd])
    layers = _hbar_layers("sd", domain)
    rule = (
        alt.Chart(pd.DataFrame({"x": [observed_sd], "t": [f"observed {observed_sd:.2f}"]}))
        .mark_rule(color=PALETTE["critical"], strokeDash=[6, 4], size=2)
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=domain)),
            tooltip=alt.Tooltip("x:Q", format=".4f", title="observed sd"),
        )
    )
    rule_text = (
        alt.Chart(pd.DataFrame({"x": [observed_sd], "t": [f"real rainfall {observed_sd:.2f}"]}))
        .mark_text(
            align="right", baseline="bottom", dx=-4, dy=-2, color=PALETTE["critical"], fontSize=12
        )
        .encode(x=alt.X("x:Q", scale=alt.Scale(domain=domain)), y=alt.value(0), text="t:N")
    )
    chart = alt.layer(*layers, data=df) + rule + rule_text
    return _upright(
        chart.properties(
            height={"step": _BAR_STEP + 4},
            title=alt.TitleParams(
                "Forecast spread (standard deviation, in)",
                subtitle="closer to the red line is better",
            ),
        )
    )


def _faceted_hbars(
    df: pd.DataFrame,
    value: str,
    facet: str,
    facet_order: list,
    fmt: str = ".3f",
    reference: float | None = None,
    domain=None,
):
    """Horizontal model bars, one stacked panel per value of `facet`."""
    df = _with_labels(df, value, fmt)
    domain = domain or _x_domain(df[value], extra=[reference] if reference is not None else ())
    layers = _hbar_layers(value, domain)
    if reference is not None:
        layers.append(
            alt.Chart()
            .mark_rule(color=_REFERENCE, strokeDash=[5, 4], size=1.5)
            .encode(x=alt.datum(reference))
        )
    return _upright(
        alt.layer(*layers)
        .properties(width=_FACET_WIDTH, height={"step": _BAR_STEP})
        .facet(row=alt.Row(f"{facet}:N", sort=facet_order, title=None), data=df, spacing=14)
    )


def intensity_bars(tables_by_model: dict, value: str = "MAE") -> alt.Chart:
    """Error per rainfall band, one panel per band. Bands with no days are dropped."""
    order = ["No Rain (0 in)", "Light (0-0.2 in)", "Moderate (0.2-0.5 in)", "Heavy (>0.5 in)"]
    frames = []
    for name, tbl in tables_by_model.items():
        t = tbl.copy()
        t["Model"] = name
        frames.append(t[["Intensity", "N", value, "Model"]])
    df = pd.concat(frames, ignore_index=True)
    df = df[df["N"] > 0]
    df["Intensity"] = df["Intensity"] + " - " + value + ", lower is better"
    order = [o + " - " + value + ", lower is better" for o in order]
    return _faceted_hbars(df, value, "Intensity", order)


def kge_components(parts_by_model: dict) -> alt.Chart:
    """Kling-Gupta components r, beta and gamma, with a reference line at 1."""
    labels = {
        "r": "r - moves with real rain (1 is ideal)",
        "beta": "beta - average level (1 is ideal)",
        "gamma": "gamma - how much it varies (1 is ideal)",
    }
    rows = [
        {"Model": m, "Component": lab, "value": float(parts[k])}
        for m, parts in parts_by_model.items()
        for k, lab in labels.items()
    ]
    df = pd.DataFrame(rows).dropna()
    return _faceted_hbars(df, "value", "Component", list(labels.values()), reference=1.0)


def skill_score_chart(skill_df: pd.DataFrame) -> alt.Chart:
    """MSE skill against each reference forecast. Zero means no better than the reference."""
    melted = skill_df.melt(id_vars="Model", var_name="Reference", value_name="skill").dropna()
    melted["Reference"] = "vs " + melted["Reference"] + " - above 0 is better"
    order = list(dict.fromkeys(melted["Reference"]))
    return _faceted_hbars(melted, "skill", "Reference", order)


def cost_effectiveness_chart(by_band: dict, series_label: str = "") -> alt.Chart:
    """MAE gained per second of extra training, per rainfall band. Negative bars are red."""
    rows = [
        {
            "Band": label.split(" (")[0],
            "value": float(v),
            "full": label,
            "sign": "earns it back" if v > 0 else "does not",
        }
        for label, v in by_band.items()
        if v is not None and np.isfinite(v)
    ]
    if not rows:
        return alt.Chart(pd.DataFrame({"x": []})).mark_point()
    df = pd.DataFrame(rows)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("Band:N", sort=list(df["Band"]), title=None),
            x=alt.X("value:Q", title="accuracy gained per second of training"),
            color=alt.Color(
                "sign:N",
                scale=alt.Scale(
                    domain=["earns it back", "does not"],
                    range=[PALETTE["ensemble"], PALETTE["critical"]],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("full:N", title="Rainfall band"),
                alt.Tooltip("value:Q", title="Cost effectiveness", format=".6f"),
            ],
        )
    )
    zero = alt.Chart(df).mark_rule(color=_REFERENCE, size=1).encode(x=alt.datum(0.0))
    title = f"Cost effectiveness by rainfall band{' - ' + series_label if series_label else ''}"
    return _upright(
        (bars + zero).properties(
            height=max(120, 34 * len(df)),
            title=alt.TitleParams(title, subtitle="right of 0 (green) is better"),
        )
    )


# Line and scatter charts


def predicted_vs_actual(actual, preds_by_model: dict) -> alt.Chart:
    """Forecast against observed rainfall, one dot per day, with the 1:1 line."""
    frames = []
    for name, p in preds_by_model.items():
        frames.append(
            pd.DataFrame(
                {
                    "Actual": np.asarray(actual, float),
                    "Predicted": np.asarray(p, float),
                    "Model": name,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    hi = float(max(df["Actual"].max(), df["Predicted"].max()))

    points = (
        alt.Chart(df)
        .mark_circle(size=34, opacity=0.45)
        .encode(
            x=alt.X(
                "Actual:Q", title="Rain that actually fell (in)", scale=alt.Scale(domain=[0, hi])
            ),
            y=alt.Y("Predicted:Q", title="Rain forecast (in)", scale=alt.Scale(domain=[0, hi])),
            color=alt.Color(
                "Model:N", scale=_MODEL_SCALE, legend=alt.Legend(orient="bottom", title=None)
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Actual:Q", format=".2f"),
                alt.Tooltip("Predicted:Q", format=".2f"),
            ],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0, hi], "y": [0, hi]}))
        .mark_line(strokeDash=[6, 4], color=_REFERENCE, size=1)
        .encode(x="x:Q", y="y:Q")
    )
    return _upright((points + diagonal).properties(height=340))


def residual_histogram(actual, preds_by_model: dict, clip: float = 20.0) -> alt.Chart:
    """Histogram of forecast minus observed, one panel per model.

    Residuals are clipped to +/-clip so a few storm-day misses don't flatten the
    rest of the distribution. The caller reports how many were clipped.
    """
    frames = []
    for name, p in preds_by_model.items():
        resid = np.asarray(p, float) - np.asarray(actual, float)
        frames.append(pd.DataFrame({"Residual": np.clip(resid, -clip, clip), "Model": name}))
    df = pd.concat(frames, ignore_index=True)

    # Layers in a facet must share its data, so the zero line uses a datum.
    bars = (
        alt.Chart()
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X(
                "Residual:Q",
                bin=alt.Bin(maxbins=45),
                title=f"Forecast minus actual, in (clipped to +/-{clip:.0f})",
            ),
            y=alt.Y("count():Q", title="Number of days"),
            color=alt.Color("Model:N", scale=_MODEL_SCALE, legend=None),
        )
    )
    zero = alt.Chart().mark_rule(color=_REFERENCE, size=1.5).encode(x=alt.datum(0.0))
    return _upright(
        alt.layer(bars, zero)
        .properties(height=190, width=230)
        .facet(column=alt.Column("Model:N", sort=MODEL_ORDER, title=None), data=df)
    )


def event_detection_chart(tables_by_model: dict, metric: str = "AUC") -> alt.Chart:
    """Detection score by rainfall threshold, one line per model. AUC gets a 0.5 chance line."""
    frames = []
    for name, tbl in tables_by_model.items():
        t = tbl.copy()
        t["Model"] = name
        frames.append(t[["Threshold (in)", metric, "N events", "Model"]])
    df = pd.concat(frames, ignore_index=True).dropna(subset=[metric])

    line = (
        alt.Chart(df)
        .mark_line(point=True, size=2)
        .encode(
            x=alt.X("Threshold (in):O", title="Rain amount that counts as an event (in)"),
            y=alt.Y(
                f"{metric}:Q", title=f"{metric} (higher is better)", scale=alt.Scale(zero=False)
            ),
            color=alt.Color(
                "Model:N", scale=_MODEL_SCALE, legend=alt.Legend(orient="bottom", title=None)
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Threshold (in):O"),
                alt.Tooltip(f"{metric}:Q", format=".4f"),
                alt.Tooltip("N events:Q", title="events"),
            ],
        )
    )
    if metric == "AUC":
        chance = (
            alt.Chart(pd.DataFrame({"y": [0.5]}))
            .mark_rule(color=PALETTE["critical"], strokeDash=[6, 4], size=1.5)
            .encode(y="y:Q", tooltip=alt.Tooltip("y:Q", title="chance"))
        )
        return _upright((line + chance).properties(height=280))
    return _upright(line.properties(height=280))


def lead_day_chart(per_lead: pd.DataFrame, value: str = "ENS RMSE") -> alt.Chart:
    """Ensemble error by lead day, with persistence and train-mean references."""
    df = per_lead.copy()
    keep = ["Lead day", "XGB method", value]
    extras = [c for c in ("Persistence RMSE", "Train-mean RMSE") if c in df.columns]
    melted = df[keep].rename(columns={value: "value"})
    melted["Series"] = "ensemble (" + melted["XGB method"].astype(str) + ")"
    frames = [melted[["Lead day", "Series", "value"]]]

    if value == "ENS RMSE":
        for col, label in [
            ("Persistence RMSE", "persistence"),
            ("Train-mean RMSE", "train-mean constant"),
        ]:
            if col in extras:
                ref = df[df["XGB method"] == df["XGB method"].iloc[0]][["Lead day", col]]
                ref = ref.rename(columns={col: "value"})
                ref["Series"] = label
                frames.append(ref[["Lead day", "Series", "value"]])

    plot = pd.concat(frames, ignore_index=True)
    return _upright(
        alt.Chart(plot)
        .mark_line(point=True, size=2)
        .encode(
            x=alt.X("Lead day:O", title="Days ahead"),
            y=alt.Y("value:Q", title=f"{value} (lower is better)", scale=alt.Scale(zero=True)),
            color=alt.Color("Series:N", legend=alt.Legend(orient="bottom", title=None)),
            strokeDash=alt.StrokeDash("Series:N", legend=None),
            tooltip=[
                alt.Tooltip("Series:N"),
                alt.Tooltip("Lead day:O"),
                alt.Tooltip("value:Q", format=".4f"),
            ],
        )
        .properties(height=300)
    )


def outlook_lines(table: pd.DataFrame) -> alt.Chart:
    """Seven-day outlook, one line per model."""
    df = table.melt(id_vars="Date", value_vars=MODEL_ORDER, var_name="Model", value_name="value")
    return _upright(
        alt.Chart(df)
        .mark_line(point=True, size=2)
        .encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%a %d %b", labelOverlap=True)),
            y=alt.Y("value:Q", title="Forecast rainfall (in)", scale=alt.Scale(zero=True)),
            color=alt.Color(
                "Model:N", scale=_MODEL_SCALE, legend=alt.Legend(orient="bottom", title=None)
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%A %d %B %Y"),
                alt.Tooltip("Model:N"),
                alt.Tooltip("value:Q", format=".2f", title="inches"),
            ],
        )
        .properties(height=280)
    )


def history_lines(df: pd.DataFrame) -> alt.Chart:
    """forecast_vs_actual_series for a Date-indexed frame with Actual and model columns."""
    return forecast_vs_actual_series(
        df.index, df["Actual"], {m: df[m] for m in MODEL_ORDER if m in df.columns}
    )


def forecast_vs_actual_series(dates, actual, preds_by_model: dict) -> alt.Chart:
    """Observed rainfall with each model's forecast over the same days."""
    frames = [
        pd.DataFrame(
            {
                "Date": pd.to_datetime(dates),
                "value": np.asarray(actual, float),
                "Series": "Observed",
            }
        )
    ]
    for name, p in preds_by_model.items():
        frames.append(
            pd.DataFrame(
                {"Date": pd.to_datetime(dates), "value": np.asarray(p, float), "Series": name}
            )
        )
    df = pd.concat(frames, ignore_index=True)
    scale = alt.Scale(domain=["Observed"] + MODEL_ORDER, range=["#8a8a8a"] + MODEL_COLOURS)
    return _upright(
        alt.Chart(df)
        .mark_line(size=1.6)
        .encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(labelOverlap=True)),
            y=alt.Y("value:Q", title="Rainfall (in)"),
            color=alt.Color(
                "Series:N", scale=scale, legend=alt.Legend(orient="bottom", title=None)
            ),
            tooltip=[
                alt.Tooltip("Date:T"),
                alt.Tooltip("Series:N"),
                alt.Tooltip("value:Q", format=".2f"),
            ],
        )
        .properties(height=300)
    )
