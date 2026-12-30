"""
Start file of the app on Streamlit Cloud.

It runs main.py afresh for every visitor and every rerun, as `streamlit run main.py` does. An import would run it
once and share its variables, such as the plots of a page, between all visitors.
"""

from pathlib import Path

import streamlit as st

MAIN = Path(__file__).with_name('main.py')


@st.cache_resource(show_spinner=False)
def _compiled(changed: float):
    return compile(MAIN.read_text(encoding='utf-8'), str(MAIN), 'exec')


exec(_compiled(MAIN.stat().st_mtime), {'__name__': '__main__', '__file__': str(MAIN)})
