"""
The orbit preview on the Load Data page.
"""

import numpy as np
import streamlit as st

from catalog import craft, resolve
from errors import LOAD_ERRORS, explained
from physics import R_E_KM as R_E
from session.request import TIME_FORMAT, interval_text
from ui.drawing import earth_image
from ui.form_parts import latest_public_date, newest, step_heading, time_range_inputs
from ui.messages import show_problem
from ui.plot_state import show_figure


def render_orbit_form():
    """Orbit projections of the spacecraft from the MEC ephemeris."""
    import plotly.graph_objects as go
    from datetime import time as dtime, timedelta
    from downloader import load_products
    from physics import shue_magnetopause, fairfield_bow_shock
    from plots import PROBE_COLORS, auto_legend, lab_style
    S = st.session_state
    step_heading(1, "Projection")
    c1, c2, c3 = st.columns([1, 1, 2])
    plane = c1.selectbox("Projection Plane", ['XY', 'XZ', 'YZ'], key="orb_plane")
    coord = c2.selectbox("Coordinates", ['GSE', 'GSM', 'SM', 'GEO'], key="orb_coord")
    S.setdefault("orb_probes", ["1", "2", "3", "4"])
    probes = c3.multiselect("Spacecraft", ["1", "2", "3", "4"], key="orb_probes", format_func=craft)
    step_heading(2, "Time Range")
    latest = latest_public_date(dict(probe='1', instrument='mec', rate='srvy', level='l2', descriptor='epht89q'))
    last = newest(latest)
    for k, v in (("orb_start_date", last - timedelta(days=3)), ("orb_start_time", dtime(0, 0)),
                 ("orb_end_date", last), ("orb_end_time", dtime(0, 0))):
        S.setdefault(k, v)
    start, end = time_range_inputs("orb_")
    days = (end - start).total_seconds() / 86400
    st.caption("One orbit takes about one day in the first mission phase and about three days since 2017. Up to 31 days."
               + (f" Ephemeris (MEC) available to {latest}." if latest else ""))
    if days <= 0:
        st.error("The end must be after the start. Change one of the two.")
    elif days > 31:
        st.warning(f"The interval is {days:.0f} days long. Choose at most 31 days.")
    if not probes:
        st.caption("Pick at least one spacecraft")
    if st.button("Plot Orbits", type="primary", width="stretch", disabled=not (0 < days <= 31) or not probes):
        S["orb_request"] = (tuple(sorted(probes)), (start.strftime(TIME_FORMAT), end.strftime(TIME_FORMAT)), coord.lower())
    if not (req := S.get("orb_request")):
        return
    probes_, trange, crd = req
    h, v = ('XYZ'.index(ch) for ch in plane)
    fig, errors, span = go.Figure(), [], 15.0
    if plane != 'YZ' and crd in ('gse', 'gsm'):       # average boundaries, P_dyn 2 nPa and B_z 0
        th = np.linspace(-np.radians(150), np.radians(150), 400)
        for r, name, color, dash in ((shue_magnetopause(np.abs(th), 2.0, 0.0), "Magnetopause, average", '#8a8a8a', 'dash'),
                                     (fairfield_bow_shock(th), "Bow shock, average", '#b0b0b0', 'dot')):
            fig.add_trace(go.Scatter(x=r * np.cos(th), y=r * np.sin(th), mode='lines', name=name, hoverinfo='skip',
                                     line=dict(color=color, width=1.2, dash=dash)))
    for p in probes_:
        try:
            with st.spinner(f"Loading the ephemeris of {craft(p)}"):
                df = load_products(resolve('mec', p, 'srvy', 'epht89q', 'Position', '', crd), list(trange))['MEC']
        except LOAD_ERRORS as e:
            errors.append(explained(e, craft(p)))
            continue
        step = max(1, len(df) // 5000)
        xyz = df[['X', 'Y', 'Z']].to_numpy()[::step] / R_E
        span = max(span, float(np.nanmax(np.abs(xyz[:, [h, v]]))) + 3)
        fig.add_trace(go.Scatter(x=xyz[:, h], y=xyz[:, v], mode='lines', name=craft(p),
                                 line=dict(color=PROBE_COLORS[p], width=1.8), customdata=df.index[::step].strftime('%Y-%m-%d %H:%M'),
                                 hovertemplate="%{customdata}<br>%{x:.1f}, %{y:.1f} R<sub>E</sub><extra>" + craft(p)
                                               + "</extra>"))
        fig.add_trace(go.Scatter(x=[xyz[-1, h]], y=[xyz[-1, v]], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=PROBE_COLORS[p], size=8)))
    if errors:
        show_problem("Not every orbit was loaded", errors, st.warning)
    if len(errors) == len(probes_):
        return
    if earth := earth_image():
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2, xanchor='center',
                             yanchor='middle', sizing='stretch', layer='above')
    lab_style(fig, height=640, xtitle=f"{plane[0]} {crd.upper()} [R<sub>E</sub>]",
              ytitle=f"{plane[1]} {crd.upper()} [R<sub>E</sub>]", title=f"MMS orbits | {interval_text(trange)}")
    fig.update_xaxes(range=[span, -span] if h == 0 else [-span, span], scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-span, span], constrain='domain')
    fig.update_layout(width=700)
    show_figure(auto_legend(fig, width=700), "orbits", scope=f"{plane}/{crd}")
    st.caption("MEC positions. Dots mark the end of each track; the four spacecraft are so close together that their "
               "tracks coincide." + (" X points to the Sun, which is on the left." if h == 0 and crd in ('gse', 'gsm') else "")
               + (" Boundaries: Shue et al. (1998) magnetopause and Fairfield (1971) bow shock for average solar wind "
                  "(P_dyn 2 nPa, B_z 0)." if plane != 'YZ' and crd in ('gse', 'gsm') else ""))
