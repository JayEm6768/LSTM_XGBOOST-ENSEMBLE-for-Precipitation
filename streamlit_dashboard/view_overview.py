"""Home page: purpose, a three-step guide, file requirements and technical details."""

import streamlit as st

import state
import ui


def render():
    import nav
    from view_forecast import sample_csv_bytes

    st.markdown(
        """
<div class="hero">
<p class="eyebrow">Precipitation Forecasting Thesis</p>
<h1>Forecast tomorrow's rainfall from your own records</h1>
<p class="dek">Upload a file of past daily rainfall and this site uses a trained LSTM plus
XGBoost ensemble model to forecast the next day, and shows how accurate that model has been
on your own data. No coding or technical background needed.</p>
</div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, _ = st.columns([1.2, 1, 2])
    if c1.button("Start a forecast", type="primary", width="stretch"):
        st.switch_page(nav.FORECAST)
    if c2.button("How to read the results", width="stretch"):
        st.switch_page(nav.HELP)

    ui.section_title("How to use this site in 3 steps")
    st.markdown(
        """
<div class="steps-grid">
  <div class="step-card"><div class="n">1</div><h4>Prepare your file</h4>
    <p>A CSV file with two columns, <b>DATE</b> and <b>PRCP</b> (rainfall in inches), one row
    per day and at least 70 days long. Not sure? Download the sample file below and copy its
    layout.</p></div>
  <div class="step-card"><div class="n">2</div><h4>Upload it and read the forecast</h4>
    <p>Open <b>Forecast</b> at the top of the page and upload your file. The forecast for the
    next day appears first, followed by a seven-day outlook.</p></div>
  <div class="step-card"><div class="n">3</div><h4>Check how reliable it is</h4>
    <p>Open <b>Performance</b> to see how close the model's forecasts were to what actually
    fell on the days in your file, explained in plain language.</p></div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(
            """
<div class="app-card">
<h3>What your file needs</h3>
<p>A CSV with two columns:</p>
<ul>
<li><b>DATE</b>, one row per day, in order, with no repeated or skipped days</li>
<li><b>PRCP</b>, precipitation in inches for that day (use zero for a dry day)</li>
</ul>
<p>At least seventy consecutive days are required, since each forecast looks back
over the prior seventy days of data. More history lets the site also check the
model's predictions against days you already know the outcome for.</p>
</div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
<div class="app-card">
<h3>Try it with a sample file</h3>
<p>No data at hand? This sample has 90 days in the correct layout. Download it, then upload
it on the Forecast page to see how the site works.</p>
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

    with st.expander(
        "Technical details for reviewers: how the model works and what this site does"
    ):
        st.markdown(
            """
<div class="app-card">
<h3>How the model works</h3>
<p>The forecast comes from two component models combined into one ensemble.</p>
<ul>
<li><span class="badge lstm">LSTM</span> a recurrent neural network that reads the
prior seventy days of precipitation as a sequence and learns temporal patterns
across that window.</li>
<li><span class="badge xgb">XGBoost</span> a gradient boosted tree model that reads
the same seventy prior days as a flat set of lag features rather than a sequence.</li>
<li><span class="badge ensemble">Ensemble</span> the two outputs are combined using
fixed weights set by each model's inverse error on a held out validation slice
during training. The weights are locked and are not refit here.</li>
</ul>
<p>Before either model sees the data, the raw precipitation series goes through a
Box Cox transform (with a lambda value fixed during training) to make the
distribution better behaved, then the transformed values are scaled to a zero to
one range for the LSTM. XGBoost works on the Box Cox values directly since tree
models do not need a bounded scale. Every prediction is transformed back to
inches before it is shown.</p>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
<div class="app-card">
<h3>What this website does and does not do</h3>
<p>The Forecast page lets you upload your own daily precipitation CSV and get
predictions from the saved model. It runs inference only: it loads the LSTM
weights, the XGBoost model, the fitted scaler, and the Box Cox lambda exactly as
they were saved after training, and applies them to your file in the same order
the training notebook uses. It never retrains, refits a scaler, or re-estimates a
lambda from your data.</p>
<p>The Performance page shows the official evaluation numbers for the current
model version, measured on its held out test set during training, so you can see
how the model performs in general before trusting a forecast on your own data.</p>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Loaded model artifacts: {state.inference.ACTIVE_MODEL_NAME} "
            f"(from models/{state.inference.ACTIVE_MODEL_NAME}/)."
        )

    st.markdown(
        """
<div class="note-box">
This site is inference only. Every number you see either comes directly from a
saved model artifact and its recorded evaluation metrics, or from running that
saved model on data you upload. Nothing shown here is invented or estimated on
the spot.
</div>
        """,
        unsafe_allow_html=True,
    )
