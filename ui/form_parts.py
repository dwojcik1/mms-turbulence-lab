"""
Parts shared by the forms on the Load Data page.
"""

from datetime import date

import streamlit as st

from session.loading import or_none
from session.request import MISSION_START


def _sync_end_date():
    """A window within one day moves with its start date. A longer one keeps the end date the
    user chose, unless that would fall before the start."""
    start, end = st.session_state["start_date"], st.session_state["end_date"]
    if end < start or end == st.session_state.get("_last_start_date"):
        st.session_state["end_date"] = start


def time_range_inputs(prefix: str = ""):
    """Start and end date and time; returns (start, end) datetimes. The defaults are set by the caller."""
    from datetime import datetime
    S, today = st.session_state, date.today()
    t1, t2, t3, t4 = st.columns(4)
    t1.date_input("Start Date", key=f"{prefix}start_date", min_value=MISSION_START, max_value=today,
                  format="YYYY-MM-DD", on_change=_sync_end_date if not prefix else None)
    t2.time_input("Start Time (UTC)", key=f"{prefix}start_time", step=60)
    t3.date_input("End Date", key=f"{prefix}end_date", min_value=MISSION_START, max_value=today, format="YYYY-MM-DD")
    t4.time_input("End Time (UTC)", key=f"{prefix}end_time", step=60)
    if not prefix:
        S["_last_start_date"] = S["start_date"]
    return (datetime.combine(S[f"{prefix}start_date"], S[f"{prefix}start_time"]),
            datetime.combine(S[f"{prefix}end_date"], S[f"{prefix}end_time"]))


def newest(latest: str | None) -> date:
    """The newest day with public data, or 40 days ago when it is not known."""
    from datetime import timedelta
    try:
        return date.fromisoformat(latest)
    except (TypeError, ValueError):
        return date.today() - timedelta(days=40)


def step_heading(number: int, title: str):
    st.markdown(f"<div class='form-step'><h2><span class='form-step-n'>{number}</span> {title}</h2></div>",
                unsafe_allow_html=True)


@st.cache_data(show_spinner=False, ttl=3600)
def _latest_public_date(spec: dict):
    from downloader import sdc_latest_date
    return sdc_latest_date(spec)


def latest_public_date(spec: dict):
    """Newest public file date of a product (asked hourly), or None. Here and elsewhere only the inner function is
    cached: it raises an error when the SDC does not answer, and Streamlit keeps no errors."""
    return or_none(_latest_public_date, spec)
