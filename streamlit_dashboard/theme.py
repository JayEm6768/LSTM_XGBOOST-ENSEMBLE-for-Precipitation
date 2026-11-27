"""Site-wide CSS, model colours and the page header. apply_theme() runs once in app.py."""

import streamlit as st

PALETTE = {
    "lstm": "#2a78d6",
    "xgb": "#eb6834",
    "ensemble": "#1baf7a",
    "good": "#0ca30c",
    "critical": "#d03b3b",
}

CSS = """
<style>
:root {
  --surface-1: #fcfcfb;
  --page-plane: #f9f9f7;
  --text-primary: #0b0b0b;
  --text-secondary: #4a4946;
  --text-muted: #6b6a64;
  --gridline: #e1e0d9;
  --accent: #1f6fc5;
  --accent-soft: rgba(31,111,197,0.08);
  --border: rgba(11,11,11,0.10);
  --card-shadow: 0 1px 2px rgba(11,11,11,0.04), 0 1px 12px rgba(11,11,11,0.03);
  --lstm: #2a78d6;
  --xgb: #eb6834;
  --ensemble: #1baf7a;
  --good: #0ca30c;
  --critical: #d03b3b;
}
@media (prefers-color-scheme: dark) {
  :root {
    --surface-1: #1a1a19;
    --page-plane: #0d0d0d;
    --text-primary: #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted: #9c9a93;
    --gridline: #2c2c2a;
    --accent: #5aa2ee;
    --accent-soft: rgba(90,162,238,0.12);
    --border: rgba(255,255,255,0.10);
    --card-shadow: 0 1px 2px rgba(0,0,0,0.3), 0 1px 16px rgba(0,0,0,0.25);
    --lstm: #3987e5;
    --xgb: #d95926;
    --ensemble: #199e70;
    --good: #0ca30c;
    --critical: #e66767;
  }
}

html, body, [class*="css"], .stApp {
  font-family: "IBM Plex Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
}
code, .stCode, [data-testid="stMetricValue"] {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
}

.stApp {
  background: var(--page-plane);
  color: var(--text-primary);
}

section[data-testid="stSidebar"] {
  background: var(--surface-1);
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * {
  color: var(--text-primary);
}

.block-container {
  max-width: 1180px;
  padding-top: 2.4rem;
  padding-bottom: 4rem;
}

.eyebrow {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 11.5px;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--text-muted);
  margin: 0 0 6px 0;
}

h1, h2, h3 {
  letter-spacing: -0.01em;
  font-weight: 600;
}

.dek {
  color: var(--text-secondary);
  font-size: 15.5px;
  line-height: 1.6;
  max-width: 72ch;
}

.app-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 22px 24px;
  box-shadow: var(--card-shadow);
  margin-bottom: 18px;
}

.app-card h3 {
  margin-top: 0;
  margin-bottom: 8px;
  font-size: 16px;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 12px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--border);
  color: var(--text-secondary);
}
.badge.lstm { border-color: var(--lstm); color: var(--lstm); }
.badge.xgb { border-color: var(--xgb); color: var(--xgb); }
.badge.ensemble { border-color: var(--ensemble); color: var(--ensemble); }

.swatch-dot {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 2px;
  margin-right: 6px;
  vertical-align: middle;
}

hr.divider {
  border: none;
  border-top: 1px solid var(--border);
  margin: 28px 0;
}

.note-box {
  border: 1px solid var(--border);
  border-left: 3px solid var(--text-muted);
  background: color-mix(in oklab, var(--text-muted) 8%, transparent);
  margin-bottom: 14px;
  border-radius: 8px;
  padding: 14px 16px;
  font-size: 13.5px;
  color: var(--text-secondary);
  line-height: 1.55;
}

.note-box.critical {
  border-left-color: var(--critical);
}

[data-testid="stMetric"] {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
}

.stButton > button, .stDownloadButton > button {
  border-radius: 8px;
  font-weight: 500;
}

footer, #MainMenu {
  visibility: hidden;
}

/* Components from ui.py */

h2.section-title {
  font-size: 22px;
  margin: 8px 0 4px 0;
}

.hero {
  padding: 6px 0 4px 0;
}
.hero h1 {
  font-size: 34px;
  line-height: 1.2;
  margin: 0 0 10px 0;
}
.hero .dek { font-size: 17px; }

/* Numbered step cards (Home, Help) */
.steps-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 16px;
  margin: 6px 0 4px 0;
}
@media (max-width: 760px) { .steps-grid { grid-template-columns: 1fr; } }
.step-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  box-shadow: var(--card-shadow);
}
.step-card .n {
  display: inline-flex; align-items: center; justify-content: center;
  width: 28px; height: 28px; border-radius: 50%;
  background: var(--accent); color: #fff;
  font-weight: 600; font-size: 14px; margin-bottom: 10px;
}
.step-card h4 { margin: 0 0 6px 0; font-size: 16px; }
.step-card p { margin: 0; color: var(--text-secondary); font-size: 14px; line-height: 1.55; }

/* Step indicator (Forecast) */
ol.stepper {
  display: flex; gap: 8px; list-style: none; padding: 0; margin: 0 0 18px 0;
  flex-wrap: wrap;
}
ol.stepper .step {
  display: flex; align-items: center; gap: 8px;
  padding: 7px 14px 7px 8px; border-radius: 999px;
  border: 1px solid var(--border); background: var(--surface-1);
  font-size: 14px; color: var(--text-muted);
}
ol.stepper .step-num {
  display: inline-flex; align-items: center; justify-content: center;
  width: 22px; height: 22px; border-radius: 50%;
  border: 1px solid var(--border); font-size: 12px; font-weight: 600;
}
ol.stepper .step.current { color: var(--text-primary); border-color: var(--accent); background: var(--accent-soft); }
ol.stepper .step.current .step-num { background: var(--accent); border-color: var(--accent); color: #fff; }
ol.stepper .step.done { color: var(--text-secondary); }
ol.stepper .step.done .step-num { background: var(--good); border-color: var(--good); color: #fff; }

/* Section callout */
.qa-box {
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent);
  background: var(--accent-soft);
  border-radius: 10px;
  padding: 14px 18px;
  margin: 6px 0 18px 0;
  font-size: 15px;
  line-height: 1.55;
  color: var(--text-primary);
}
.qa-box .qa-r { margin-top: 8px; color: var(--text-secondary); font-size: 14px; }
.qa-label {
  display: block;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--text-muted); margin-bottom: 2px;
}

.chart-note {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface-1);
  padding: 10px 14px;
  margin: -6px 0 22px 0;
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--text-secondary);
}
.chart-note b { color: var(--text-primary); }

.reading-note {
  font-size: 13.5px;
  color: var(--text-secondary);
  margin: -4px 0 18px 0;
  line-height: 1.5;
}

/* Forecast headline card */
.answer-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-top: 4px solid var(--ensemble);
  border-radius: 14px;
  padding: 20px 24px;
  box-shadow: var(--card-shadow);
  margin-bottom: 14px;
}
.answer-card .label { font-size: 14px; color: var(--text-secondary); }
.answer-card .value {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 40px; font-weight: 600; line-height: 1.15; margin: 4px 0;
}
.answer-card .value small { font-size: 18px; font-weight: 500; color: var(--text-secondary); }
.answer-card .band {
  display: inline-block; margin-top: 4px; padding: 3px 10px; border-radius: 999px;
  background: color-mix(in oklab, var(--ensemble) 14%, transparent);
  color: var(--text-primary); font-size: 13.5px;
}

/* Summary tiles (Performance) */
.summary-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 14px;
}
@media (max-width: 760px) { .summary-grid { grid-template-columns: 1fr; } }
.summary-tile {
  background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px;
  padding: 16px 18px; box-shadow: var(--card-shadow);
}
.summary-tile .k { font-size: 13px; color: var(--text-muted); }
.summary-tile .v {
  font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 26px; font-weight: 600; margin: 2px 0 6px 0;
}
.summary-tile .s { font-size: 14px; color: var(--text-secondary); line-height: 1.5; }

table.glossary { width: 100%; border-collapse: collapse; margin: 0 0 18px 0; font-size: 14.5px; }
table.glossary td {
  border-top: 1px solid var(--border); padding: 10px 12px; vertical-align: top; line-height: 1.55;
}
table.glossary td:first-child { width: 190px; white-space: nowrap; }
table.glossary .glossary-read { color: var(--text-secondary); font-size: 13.5px; }
@media (max-width: 640px) { table.glossary td:first-child { width: auto; white-space: normal; } }

/* Section switcher */
[data-testid="stButtonGroup"] { margin: 4px 0 10px 0; }
[data-testid="stButtonGroup"] button { min-height: 40px; font-size: 14.5px; }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, dek: str = ""):
    parts = [f'<p class="eyebrow">{eyebrow}</p>', f"<h1>{title}</h1>"]
    if dek:
        parts.append(f'<p class="dek">{dek}</p>')
    st.markdown("".join(parts), unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
