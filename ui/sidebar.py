"""
The sidebar: the loaded request, neighboring intervals, links, export and colors.
"""

import streamlit as st

from errors import LOAD_ERRORS, explained
from palettes import DEFAULT_PALETTE, PALETTE_HELP, PALETTE_NAMES, swatch_html
from session.loading import restore_request, shift_request
from session.positions import region_label
from session.request import go_to, request_summary, share_link, share_params
from ui.messages import show_problem
from ui.mission_info import view_mission_modal
from ui.text import duration_text


def _sb_label(text: str, first: bool = False):
    st.markdown(f"<div class='sb-label{' first' if first else ''}'>{text}</div>", unsafe_allow_html=True)


ORIGINAL = "Original Files of the SDC (CDF)"


def _render_export(data: dict):
    from export import BIG, FORMATS, WHOLE, to_bytes
    S = st.session_state
    fmt = st.selectbox("Format", list(FORMATS) + ([ORIGINAL] if S.download_info.get('sdc') else []), key="export_format",
                       help="CDF is the format of the space physics archives, read by PySPEDAS, SPEDAS and Autoplot. netCDF "
                            "is common in models and in Python, MATLAB and IDL. The original files hold every variable, "
                            "for the whole time each file covers.")
    if fmt == ORIGINAL:
        _render_original_files()
        return
    ext, mime = FORMATS[fmt]
    names = list(data) + (["All Loaded Data"] if ext in WHOLE and len(data) > 1 else [])
    if S.get("export_dataset") not in names:
        S.pop("export_dataset", None)
    name = names[0] if len(names) == 1 else st.selectbox("Dataset", names, key="export_dataset")
    chosen = data if name == "All Loaded Data" else {name: data[name]}
    if ext not in WHOLE and len(data[name]) > BIG:
        st.caption(f"{len(data[name]):,} rows: compressed with gzip")
        ext, mime = f"{ext}.gz", "application/gzip"
    stem = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
    st.download_button(f"Download {fmt.split(' (')[0].split(',')[0]}", data=lambda: to_bytes(chosen, ext.split('.')[0]),
                       file_name=f"mms_{stem}.{ext}", mime=mime, width="stretch", on_click="ignore")


def _render_original_files():
    from downloader import export_sdc_files
    S, info = st.session_state, st.session_state.download_info
    key, ready = (info['sdc'], info['trange']), S.get("cdf_export")
    if ready and ready["key"] == key:
        st.download_button(f"Download {ready['name']}", data=ready["bytes"], file_name=ready["name"],
                           mime="application/octet-stream", width="stretch", on_click="ignore")
    elif st.button("Prepare the Files", width="stretch"):
        try:
            with st.spinner("Collecting the CDF files"):
                name, content = export_sdc_files(info['sdc'], info['trange'])
            S["cdf_export"] = {"key": key, "name": name, "bytes": content}
            st.rerun()
        except LOAD_ERRORS as e:
            show_problem("The files were not collected", explained(e))


def _render_color_choice():
    """One palette for the spectrograms and lines of every figure."""
    if st.session_state.get("palette") not in PALETTE_NAMES:
        st.session_state["palette"] = DEFAULT_PALETTE
    name = st.selectbox("Color Palette", PALETTE_NAMES, key="palette", help=PALETTE_HELP)
    st.markdown(swatch_html(name), unsafe_allow_html=True)


def render_sidebar():
    import pandas as pd
    S = st.session_state
    with st.sidebar:
        # Logo at the top of the sidebar (placed by CSS in the header row); opens the home page
        if st.button("MMS Turbulence Laboratory, home", key="sb_logo"):
            go_to('load')
        data, req = S.get('data') or {}, S.get('request')
        loaded = bool(S.get('data_loaded') and data and req)
        if loaded:
            _sb_label("Loaded Data", first=True)
            if req.get('file'):
                st.markdown(f"<div class='sb-card'><b>{req['file']}</b><br>{len(data)} variable"
                            f"{'s' if len(data) != 1 else ''}</div>", unsafe_allow_html=True)
            else:
                products, sc, when = request_summary(req, S.download_info.get('loaded'))
                reg = next((r for p, t in S.download_info['contexts'] if (r := region_label(p, t))), '')
                st.markdown(f"<div class='sb-card'><b>{products}</b><br>{sc}, "
                            f"{duration_text(*[pd.Timestamp(t) for t in req['trange']])}<br><span class='mono'>{when}</span>"
                            + (f"<br>{reg}" if reg else "") + "</div>", unsafe_allow_html=True)
                for col, label, direction, side in zip(st.columns(2), ("← Earlier", "Later →"), (-1, 1), ("before", "after")):
                    if col.button(label, width="stretch", help=f"Same products, the window just {side} this one"):
                        with st.spinner("Loading"):
                            shift_request(direction)
                        st.rerun()
            if missing := S.get('load_warnings'):
                show_problem("Not everything was loaded", missing, st.warning)
            if err := S.pop('sidebar_error', None):
                show_problem("That window was not loaded", err, st.warning)
            c1, c2 = st.columns(2)
            if c1.button("New Request", width="stretch", help="Back to the data form, filled in with this request"):
                go_to('load')
            history = [h for h in S.get('history', []) if h != req]
            with c2.popover("Recent", width="stretch", disabled=not history):
                for i, h in enumerate(history):
                    if st.button(", ".join(request_summary(h)), key=f"hist_{i}", type="tertiary"):
                        with st.spinner("Loading"):
                            restore_request(h)
                        st.rerun()

            _render_color_choice()

        _sb_label("Tools", first=not loaded)
        c1, c2 = st.columns(2)
        if loaded:
            with c1.popover("Export", width="stretch"):
                _render_export(data)
            if share_params():
                with c2.popover("Share Link", width="stretch"):
                    st.caption("This link reopens the same products, spacecraft, interval and page. "
                               "The address bar holds it too.")
                    st.code(share_link(), language=None, wrap_lines=True)
            c1, c2 = st.columns(2)
        if c1.button("Mission Info", width="stretch", help="About the MMS mission"):
            view_mission_modal()
        st.checkbox("Show Timing", key="perf_telemetry", help="Show how long downloads and computations take")
        st.markdown("<div class='sidebar-author'>Built by "
                    "<a href='https://dwojcik1.github.io' target='_blank'>Dariusz A. Wójcik</a></div>",
                    unsafe_allow_html=True)
