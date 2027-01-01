"""
Load Data, the first page.
"""

import streamlit as st

from session.request import go_to, request_summary
from ui.orbit_form import render_orbit_form
from ui.request_form import render_nasa_download_form
from ui.upload_form import render_upload_form

APP_NAME = "MMS Turbulence Lab"
APP_LEDE = (
    "Turbulence diagnostics for data of NASA's Magnetospheric Multiscale (MMS) mission. Choose an instrument and an "
    "interval, load it from the MMS Science Data Center or NASA CDAWeb, then open any page in the sidebar."
)


@st.cache_resource(show_spinner=False)
def _last_updated() -> str:
    """Date of the deployed build: the last commit, else the newest source file."""
    import subprocess
    from datetime import datetime
    from pathlib import Path
    here = Path(__file__).parents[1]
    try:
        out = subprocess.run(['git', 'log', '-1', '--format=%cI'], cwd=here, capture_output=True,
                             text=True, timeout=5).stdout.strip()
        when = datetime.fromisoformat(out)
    except (OSError, subprocess.SubprocessError, ValueError):       # no git, or not a repository
        when = datetime.fromtimestamp(max(f.stat().st_mtime for d in ('.', 'session', 'ui', 'views')
                                          for f in (here / d).glob('*.py')))
    return f"{when.day} {when:%B %Y}"


def render_data_loader():
    st.container(key="home_head").markdown(f"# {APP_NAME}")
    st.markdown(f"<p class='lede'>{APP_LEDE}</p>", unsafe_allow_html=True)

    req = st.session_state.get('request')
    if st.session_state.get('data_loaded') and req:
        loaded = ", ".join(x for x in request_summary(req, st.session_state.download_info.get('loaded')) if x)
        c1, c2 = st.columns([5, 2], vertical_alignment="center")
        c1.markdown(f"<div class='loaded-banner'><span>Loaded</span> {loaded}</div>", unsafe_allow_html=True)
        if c2.button("Back to Analysis", width="stretch"):
            go_to('ts')

    mode = st.segmented_control(
        "Start With", ["Load MMS Data", "Plot Orbits", "Upload CDF File"],
        default="Load MMS Data", key="start_mode", label_visibility="collapsed",
    ) or "Load MMS Data"
    if mode == "Load MMS Data":
        render_nasa_download_form()
    elif mode == "Plot Orbits":
        render_orbit_form()
    else:
        render_upload_form()

    st.markdown(
        f"""
        <div class="ack">
            This work relies on the efforts of the whole MMS team, including instrument development,
            science operations and the Science Data Center at the University of Colorado.
            <a href="https://doi.org/10.1007/s11214-015-0164-9" target="_blank">Burch et al. 2016, Space Sci. Rev.</a>
            <p class="author">Built by <a href="https://dwojcik1.github.io" target="_blank">Dariusz A. Wójcik</a>.
            Last updated {_last_updated()}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_citation()


APP_URL = "https://mms-turbulence-lab.streamlit.app"
SOURCE_URL = "https://github.com/dwojcik1/mms-turbulence-lab"
APP_DOI = ""        # the DOI of all versions from Zenodo, once there is one, for example 10.5281/zenodo.1234567


def _render_citation():
    """How to cite the app, folded at the bottom of the first page."""
    year = _last_updated()[-4:]
    link = f"https://doi.org/{APP_DOI}" if APP_DOI else APP_URL
    field = f"  doi     = {{{APP_DOI}}},\n" if APP_DOI else ""
    with st.expander("How to Cite This App", icon=":material/format_quote:", type="compact", key="quiet_cite"):
        st.caption("Reference")
        st.code(f"Wójcik, D. A. ({year}). {APP_NAME} [Computer software]. {link}", language=None, wrap_lines=True)
        st.caption("Sentence for the acknowledgements, methods or data availability section")
        st.code(f"Figures and analysis were made with the {APP_NAME} (Wójcik, {year}; {link}), which reads the data "
                "from the MMS Science Data Center and NASA CDAWeb.", language=None, wrap_lines=True)
        st.caption("BibTeX")
        st.code(f"@software{{wojcik_mms_turbulence_lab,\n  author  = {{W{{\\'o}}jcik, Dariusz A.}},\n"
                f"  title   = {{{APP_NAME}}},\n  year    = {{{year}}},\n{field}  url     = {{{APP_URL}}},\n"
                f"  note    = {{Source code: {SOURCE_URL}}}\n}}", language="bibtex", wrap_lines=True)
        st.caption("Please also cite the instrument papers of the data you use, "
                   "[Burch et al. (2016)](https://doi.org/10.1007/s11214-015-0164-9) for the mission, and the MMS "
                   "Science Data Center.")
