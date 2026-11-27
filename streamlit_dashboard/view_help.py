"""Help & Glossary page: quick guide, FAQ and glossary."""

import html

import streamlit as st

import inference
import ui
from glossary import GLOSSARY
from theme import page_header

FAQ = [
    (
        "My file was rejected. What do I do?",
        "The message on the Forecast page says what is wrong. The most common causes are: the "
        "columns are not named DATE and PRCP; the PRCP column contains text (for example 'T' "
        "for trace, or blank cells); or the file has fewer than 70 days. Download the sample "
        "CSV from the Home or Forecast page and match its layout.",
    ),
    (
        "Which number should I use?",
        "The Ensemble forecast, shown in green and in the large card at the top of the results. "
        "The LSTM and XGBoost numbers are the two ingredients it is blended from.",
    ),
    (
        "Why is the forecast almost never exactly zero?",
        "The model outputs an expected amount, not a yes or no. On a dry day it usually gives a "
        "small number close to zero. Anything below about 0.05 inches can be read as dry.",
    ),
    (
        "Why can R2 be negative?",
        "R2 compares the forecast with guessing the average every day. Daily rainfall is mostly "
        "zeros with a few very wet days, so even a useful forecast can score below zero on R2. "
        "That is why the site also shows rain-warning scores like AUC, which measure whether the "
        "forecast tells wet days from dry ones.",
    ),
    (
        "Does uploading my file change the model?",
        "No. The site only uses a model that was already trained. Your file is used to make "
        "forecasts and to check them, and it is not stored after you close the page.",
    ),
    (
        "What is the difference between the Performance sections and the Training reference?",
        "Most Performance sections are calculated from the file you uploaded. The Training "
        "reference shows the official thesis results, measured when the model was built, and "
        "does not change.",
    ),
]


def render():
    page_header(
        eyebrow="Help",
        title="Help And Glossary",
        dek="How to use the site, answers to common questions, and every term explained in "
        "plain language. Hovering over a table column anywhere on the site shows the same "
        "explanations.",
    )

    ui.section_title("Quick guide")
    st.markdown(
        """
<div class="steps-grid">
  <div class="step-card"><div class="n">1</div><h4>Forecast</h4>
    <p>Upload your CSV. The next-day forecast appears at the top. Use <b>Explore the
    details</b> for the seven-day outlook and how the model did on your past days.</p></div>
  <div class="step-card"><div class="n">2</div><h4>Performance</h4>
    <p>Read the three summary tiles first. Then pick a section with the buttons under them.
    Every section starts by saying which question it answers.</p></div>
  <div class="step-card"><div class="n">3</div><h4>Look things up</h4>
    <p>Hover over a column header or the small question mark next to a score, or search
    this page with Ctrl+F, for any term you do not know.</p></div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    ui.section_title("Common questions")
    for q, a in FAQ:
        with st.expander(q):
            st.write(a)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    ui.section_title("Glossary")
    for group, terms in GLOSSARY.items():
        st.markdown(f"##### {html.escape(group)}")
        rows = "".join(
            f"<tr><td><b>{html.escape(term)}</b></td><td>{html.escape(meaning)}"
            + (f"<br><span class='glossary-read'>{html.escape(reading)}</span>" if reading else "")
            + "</td></tr>"
            for term, (meaning, reading) in terms.items()
        )
        st.markdown(f'<table class="glossary">{rows}</table>', unsafe_allow_html=True)

    st.caption(
        f"Model in use: {inference.ACTIVE_MODEL_NAME} (from models/{inference.ACTIVE_MODEL_NAME}/). "
        "This site loads a model that was already trained elsewhere; it does not train or tune "
        "anything itself."
    )
