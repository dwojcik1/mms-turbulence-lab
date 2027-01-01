"""
How long downloads and computations take, shown when the user asks for it in the sidebar.
"""

import time
from contextlib import contextmanager

import streamlit as st


@contextmanager
def timed(label: str):
    if not st.session_state.get("perf_telemetry"):
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        st.caption(f"Timing: {label} {time.perf_counter() - start:.2f}s")
