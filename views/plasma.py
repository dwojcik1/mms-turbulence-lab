"""
Plasma Parameters.
"""

import re

import numpy as np
import streamlit as st

from catalog import craft
from errors import LOAD_ERRORS, TOO_SHORT, explained, NoData
from session.plasma import FPI_RATES, fpi_moments, known_plasma, mean_over
from session.positions import formation_geometry
from ui.controls import compute_plasma_button, control_row, pick_context, server_only
from ui.datasets import interval_title, title_span
from ui.drawing import subsample
from ui.messages import show_problem
from ui.plot_state import details_area, plot_suffix, show_figure, show_notes, widget_key
from ui.text import table_html


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _plasma_series(probe: str, trange: tuple, rate: str):
    """Every plasma parameter at the times of the FPI ion moments. Faster data (FGM, burst electrons) are averaged
    over each ion sample. Returns (frame, units, source); VAx, VAy, VAz are the Alfvén velocity in GSE."""
    import pandas as pd
    from downloader import load_fgm
    from physics import plasma_parameters, alfven_units
    n, t, v = fpi_moments(probe, rate, trange)
    index = n['DIS'].index
    if len(index) < 2:
        raise NoData(f"fewer than two FPI {FPI_RATES[rate]} samples in this interval", TOO_SHORT)
    b = mean_over(index, load_fgm(list(trange), probe, 'brst' if rate == 'brst' else 'srvy')[['Bx', 'By', 'Bz', 'Bt']])
    gap = 1.5 * pd.Series(index).diff().median()

    def at(x):
        if len(x) > 1.5 * len(index):
            return mean_over(index, x.to_frame())[:, 0]
        return x[~x.index.duplicated()].reindex(index, method='nearest', tolerance=gap).to_numpy(dtype=float)
    pos = lambda x: np.where(np.asarray(x, dtype=float) > 0, np.asarray(x, dtype=float), np.nan)
    n_i = pos(n['DIS'])
    with np.errstate(invalid='ignore', divide='ignore'):
        params = plasma_parameters(pos(b[:, 3]), n_i, pos(at(n['DES'])), pos(at(t['DIS'])), pos(at(t['DES'])),
                                   pos(at(v['Vt'])))
        va = np.column_stack([alfven_units(b[:, j], 1.0) / np.sqrt(n_i) for j in range(3)])
    frame = pd.DataFrame({k: x for k, (x, _) in params.items()}, index=index)
    frame[['VAx', 'VAy', 'VAz']] = va
    return (frame, {k: u for k, (_, u) in params.items()},
            f"FPI {FPI_RATES[rate]} moments and FGM {'burst' if rate == 'brst' else 'survey'}, faster data averaged over "
            "each ion sample")


_V_A = 'Alfvén speed V_A'


def _html_symbol(name: str) -> str:
    """'Alfvén speed V_A' as 'Alfvén speed V<sub>A</sub>'."""
    return re.sub(r'_(\w+)', r'<sub>\1</sub>', name)


def _plasma_panel(frame, unit: str, name: str, median: float = None, points: int = 20_000) -> dict:
    """Panel of one plasma parameter against time, with the interval median dashed. The Alfvén speed comes
    with the components of the Alfvén velocity."""
    import textwrap
    from plots import COMPONENT_COLORS
    cols = [name] + (['VAx', 'VAy', 'VAz'] if name == _V_A else [])
    sub = subsample(frame[cols], points)
    label = "|V<sub>A</sub>|" if len(cols) > 1 else _html_symbol(name)
    traces = [(label, sub.index, sub[name].to_numpy(), '#000000')]
    traces += [(f"V<sub>A{c[-1]}</sub>", sub.index, sub[c].to_numpy(), COMPONENT_COLORS[i])
               for i, c in enumerate(cols[1:])]
    title = "Alfvén velocity V_A GSE" if len(cols) > 1 else name
    return {'kind': 'lines', 'traces': traces,
            'median': float(median) if median is not None and np.isfinite(median) else None,
            'ytitle': _html_symbol("<br>".join(textwrap.wrap(title, 18))) + (f"<br>[{unit}]" if unit else "")}


def _toggle_parameter(key: str, name: str):
    chosen = st.session_state.setdefault(key, [])
    if name in chosen:
        chosen.remove(name)
    else:
        chosen.append(name)
        st.toast(f"{name} is plotted below, in the order of the tables", icon=":material/arrow_downward:")


def _render_plasma_series(info, params: dict, chosen: list, medians: bool, rate: str):
    """The parameters clicked in the tables against time."""
    from plots import plot_stack
    probe, trange = info['probe'], tuple(info['trange'])
    try:
        with st.spinner("Computing the parameters at every ion sample"):
            frame, units, source = _plasma_series(probe, trange, rate)
    except LOAD_ERRORS as e:
        show_problem("The parameters were not computed against time", explained(e))
        return
    empty = [n for n in chosen if not np.isfinite(frame[n]).any()]
    for n in empty:
        st.warning(f"{n} is not plotted: the data it needs have no valid values in this interval. Try another interval"
                   " or the other data rate.")
    shown = [n for n in chosen if n not in empty]
    if not shown:
        return
    panels = [_plasma_panel(frame, units[n], n, params[n][0] if medians else None) for n in shown]
    show_figure(plot_stack(panels, title=interval_title(probe, "Plasma Parameters", '', title_span(frame, trange)),
                           panel_height=280 if len(shown) == 1 else 170), "plasma_parameters",
                scope=f"{probe}/{trange[0]}/{'/'.join(shown)}")
    with details_area():
        cols = shown + (['VAx', 'VAy', 'VAz'] if _V_A in shown else [])
        table = frame[cols].rename(columns={n: f"{n} [{units[n]}]" if units.get(n) else n for n in shown}
                                   | {f"VA{c}": f"VA{c} GSE [km/s]" for c in 'xyz'})
        st.download_button("Download These Parameters (CSV)", table.to_csv(index_label='time'),
                           f"mms{probe}_plasma_parameters.csv", "text/csv", on_click="ignore", key=f"pp_csv{plot_suffix()}")
        st.caption(f"{craft(probe)}, {source}, {len(frame):,} times. Dashed: the median from the table.")


def render_plasma_page(datasets: dict, info: dict):
    if server_only(info):
        return
    bar = control_row()
    info = pick_context(bar, info, "pp_context")
    probe = info['probe']
    res = known_plasma(info)
    if res is None:
        st.caption(f"Uses |B| from FGM and ion and electron moments from FPI on {craft(probe)}, as medians over the "
                   "loaded interval. FPI fast survey moments are used, burst moments when fast survey is missing. They "
                   "are downloaded if not loaded already. Once computed, every parameter can also be plotted against "
                   "time.")
        compute_plasma_button(info, "pp_compute")
        return
    inp, params = res
    names = list(params)
    groups = [("Plasma", names[:10]), ("Frequencies", names[10:15]), ("Lengths", names[15:19]),
              ("Taylor-Shifted Frequencies", names[19:])]
    pick_key = f"pp_chosen{plot_suffix()}"
    chosen = st.session_state.setdefault(pick_key, [])
    rates = {word.title(): rate for rate, word in FPI_RATES.items()}
    rate = bar.segmented_control("Moments in the Plots", list(rates), default=FPI_RATES[inp['rate']].title(), key=widget_key("pp_rate"),
                                 required=True, help="Fast survey: one value in 4.5 s. Burst: one in 0.15 s, only in burst "
                                                     "intervals. The table always shows the medians named at the bottom.")
    medians = bar.checkbox("Show Medians", value=True, key=widget_key("pp_medians"), help="Dashed line at the value of the table")
    st.caption("Click a parameter to plot it against time.")

    def _table(title, chunk, slot):
        st.markdown(f"**{title}**")
        with st.container(key=f"pp_rows_{slot}{plot_suffix()}"):
            for n in chunk:
                c_name, c_value = st.columns([5, 2], vertical_alignment="center", gap="small")
                on = n in chosen
                c_name.button(n, key=f"pp_btn_{n}{plot_suffix()}", type="primary" if on else "tertiary",
                              icon=":material/check:" if on else ":material/show_chart:", on_click=_toggle_parameter,
                              args=(pick_key, n), help=f"{'Remove' if on else 'Show'} the plot of {n} against time")
                c_value.markdown(f"<div class='pp-value'>{params[n][0]:.4g} <span>{params[n][1]}</span></div>",
                                 unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        _table(*groups[0], 0)
        _table(*groups[2], 2)
    with c2:
        _table(*groups[1], 1)
        _table(*groups[3], 3)
    if chosen:         # in the order of the tables, whatever the order of the clicks
        _render_plasma_series(info, params, [n for n in names if n in chosen], medians, rates[rate])
    mach = params['Alfvén Mach number V/V_A'][0]
    if mach < 2:
        st.warning(f"The flow is slow compared with the Alfvén speed (V/V_A = {mach:.2g}). Taylor's hypothesis is "
                   "unreliable here: read the Taylor-shifted frequencies as rough guides only.")
    with details_area():
        show_notes(f"{craft(probe)}, {inp['source']}, medians over the interval. Proton-electron plasma. "
                   "T = (T∥ + 2T⊥)/3, v_th = √(2kT/m), ρ = v_th/Ω_c, d = c/ω_p. The "
                   "Taylor-shifted frequency f = |V_i| / 2πL puts a length L on the spacecraft-frame frequency axis; it "
                   "holds when |V_i| ≫ V_A and fails in slow flows. Mark these frequencies on the PSD and wavelet pages. "
                   "In the plots each value comes from the density, temperature, flow speed and field at that time, so the "
                   "value of the table, computed from the medians of the interval, can differ slightly from the median of "
                   "the curve. The Alfvén velocity V_A = B/√(μ₀ρ) is a vector along the magnetic field.")
        box = st.expander("Spacecraft Separation in Plasma Scales", type="compact", key=widget_key("quiet_separation"),
                          on_change="rerun")
        if box.open:
            with box:
                _render_separation(tuple(info['trange']), params)


def _render_separation(trange: tuple, params: dict):
    """The size of the tetrahedron in plasma scales."""
    try:
        with st.spinner("Loading the positions of the four spacecraft"):
            sep = float(formation_geometry(trange)[0]['mean_sep'].median())
    except LOAD_ERRORS as e:
        show_problem("The separation is not available", explained(e), st.warning)
        return
    names = ('Electron inertial length d_e', 'Electron gyroradius ρ_e', 'Ion inertial length d_i', 'Ion gyroradius ρ_i')
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(table_html([(f"Separation / {_html_symbol(n.split()[-1])}", f"{sep / params[n][0]:.3g}") for n in names]),
                unsafe_allow_html=True)
    c2.caption(f"Mean separation {sep:.1f} km. Below 1 the tetrahedron resolves that scale; gradient and curlometer "
               "estimates need separations smaller than the structure.")
