"""Page registry, shared so any page can link to another."""

import streamlit as st

import view_forecast
import view_help
import view_overview
import view_performance

HOME = st.Page(view_overview.render, title="Home", url_path="home", default=True)
FORECAST = st.Page(view_forecast.render, title="Forecast", url_path="forecast")
PERFORMANCE = st.Page(view_performance.render, title="Performance", url_path="performance")
HELP = st.Page(view_help.render, title="Help & Glossary", url_path="help")

ALL = [HOME, FORECAST, PERFORMANCE, HELP]
