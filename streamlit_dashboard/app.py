"""Streamlit front end for the LSTM + XGBoost precipitation ensemble.

Run from the project root with the project's virtual environment (the saved
LSTM needs Keras 3.15 or newer):

    .venv\\Scripts\\python.exe -m streamlit run streamlit_dashboard/app.py

Files:
    app.py               entry point and top navigation
    nav.py               page registry
    theme.py             CSS and page header
    ui.py                shared page components
    glossary.py          plain-language definitions (glossary page and table tooltips)
    state.py             cached model loading and metrics
    inference.py         loads the saved artifacts and runs inference; no training
    view_overview.py     Home
    view_forecast.py     Forecast (CSV upload)
    view_performance.py  Performance
    view_help.py         Help & Glossary
"""

import streamlit as st

st.set_page_config(
    page_title="Precipitation Ensemble",
    layout="wide",
    initial_sidebar_state="collapsed",
)

import nav  # noqa: E402  st.Page objects must be created after set_page_config
import state  # noqa: E402
from theme import apply_theme  # noqa: E402

apply_theme()
state.start_background_load()

page = st.navigation(nav.ALL, position="top")
page.run()
