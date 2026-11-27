"""Reusable page components: callouts, notes, the step indicator and tables."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from glossary import COLUMN_HELP


def table(df: pd.DataFrame, help_overrides: dict | None = None, **kwargs):
    """Dataframe with a plain-language tooltip on each known column header."""
    helps = {**COLUMN_HELP, **(help_overrides or {})}
    config = {c: st.column_config.Column(help=helps[c]) for c in df.columns if c in helps}
    kwargs.setdefault("hide_index", True)
    kwargs.setdefault("width", "stretch")
    st.dataframe(df, column_config=config, **kwargs)


def answers(question: str, how_to_read: str = ""):
    """Callout at the top of a section: the question it answers and how to read it."""
    body = (
        '<div class="qa-q"><span class="qa-label">This section answers</span>'
        f"{html.escape(question)}</div>"
    )
    if how_to_read:
        body += f'<div class="qa-r"><span class="qa-label">How to read it</span>{how_to_read}</div>'
    st.markdown(f'<div class="qa-box">{body}</div>', unsafe_allow_html=True)


def reading_note(text: str):
    st.markdown(f'<p class="reading-note">{text}</p>', unsafe_allow_html=True)


def chart_note(key_or_text: str):
    """'How to read this chart' box. Accepts a key of charts.CHART_NOTES or raw text."""
    from charts import CHART_NOTES

    text = CHART_NOTES.get(key_or_text, key_or_text)
    st.markdown(
        f'<div class="chart-note"><span class="qa-label">How to read this chart</span>{text}</div>',
        unsafe_allow_html=True,
    )


def stepper(steps: list[str], current: int):
    """Step indicator. `current` is the 0-based index of the active step."""
    items = []
    for i, label in enumerate(steps):
        state = "done" if i < current else ("current" if i == current else "todo")
        items.append(
            f'<li class="step {state}"><span class="step-num">{i + 1}</span>'
            f'<span class="step-label">{html.escape(label)}</span></li>'
        )
    st.markdown(f'<ol class="stepper">{"".join(items)}</ol>', unsafe_allow_html=True)


def section_title(title: str, dek: str = ""):
    st.markdown(f"<h2 class='section-title'>{html.escape(title)}</h2>", unsafe_allow_html=True)
    if dek:
        st.markdown(f'<p class="dek">{dek}</p>', unsafe_allow_html=True)


def switcher(label: str, options: list[str], key: str, default: str | None = None) -> str:
    """Segmented control that picks one view to render.

    Used instead of st.tabs because tabs render every panel on each rerun.
    """
    default = default or options[0]
    if st.session_state.get(key) not in options:
        last = st.session_state.get(f"_{key}_last")
        st.session_state[key] = last if last in options else default
    choice = st.segmented_control(
        label, options, key=key, selection_mode="single", label_visibility="collapsed"
    )
    if choice is None:  # clicking the active option deselects it
        choice = st.session_state.get(f"_{key}_last", default)
    st.session_state[f"_{key}_last"] = choice
    return choice
