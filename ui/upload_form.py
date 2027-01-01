"""
Upload of a CDF file on the Load Data page.
"""

import streamlit as st

from errors import LOAD_ERRORS, explained
from session.loading import forget_page_settings
from session.request import go_to
from ui.form_parts import step_heading
from ui.messages import show_problem


@st.cache_data(show_spinner=False, ttl=3600, max_entries=2)
def _read_upload(raw: bytes) -> dict:
    from downloader import read_cdf
    return read_cdf(raw)


def render_upload_form():
    """Upload a CDF file: its scalar and vector variables become datasets."""
    step_heading(1, "Upload a CDF File")
    up = st.file_uploader("CDF File", type=['cdf'], label_visibility="collapsed",
                          help="A CDF file from MMS or another space physics mission.")
    if up is None:
        st.caption("Variables with one value or a 3-component vector per time are read, each on its own time axis. "
                   "Plasma parameters, the cascade rate, the overview and the solar wind need data loaded from the SDC.")
        return
    try:
        with st.spinner("Reading the file"):
            found = _read_upload(up.getvalue())
    except LOAD_ERRORS as e:
        show_problem("The file was not opened", explained(e))
        return
    step_heading(2, "Variables")
    kind = {n: df.attrs.get('kind', '') for n, df in found.items()}
    first = [n for n in found if kind[n] == 'vector'] or list(found)
    picked = st.multiselect("Variables", list(found), default=first[:3], key=f"up_vars_{up.file_id}",
                            format_func=lambda n: f"{n} ({kind[n]}, {len(found[n]):,} samples)")
    st.caption(f"{len(found)} time series in {up.name}")
    if st.button("Open the Variables", type="primary", width="stretch", disabled=not picked):
        S = st.session_state
        S.data = {n: found[n] for n in picked}
        S.data_loaded, S.subsample_cache, S.load_warnings = True, {}, []
        S.download_info = {'contexts': [], 'file': up.name}
        S.request = {'specs': [], 'file': up.name}
        forget_page_settings()
        go_to('ts')
