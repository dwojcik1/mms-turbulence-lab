"""
Event Overview.
"""

import streamlit as st

from catalog import craft, resolve
from errors import LOAD_ERRORS, explained, NoData
from session.loading import has_values
from session.plasma import scalar_temperature
from session.timing import timed
from ui.controls import control_row, server_only
from ui.datasets import interval_title, title_span
from ui.drawing import DRAWN_POINTS, spectrogram_panel, subsample
from ui.messages import show_problem
from ui.plot_state import current, details_area, plot_suffix, show_figure, show_notes, widget_key

_OVERVIEW_PANELS = ["Magnetic Field B", "Electric Field E", "Density", "Ion Velocity", "Electron Velocity",
                    "Temperature", "Ion Spectrogram", "Electron Spectrogram"]
_OVERVIEW_DEFAULT = ["Magnetic Field B", "Density", "Ion Velocity", "Ion Spectrogram", "Electron Spectrogram"]


def _overview_loader(name: str, probe: str, burst: bool, tr: list, errors: list) -> dict:
    """{species: DataFrame} of one panel; '' for a field."""
    from downloader import load_fgm, load_products
    rate = 'brst' if burst else 'fast'
    if name == "Magnetic Field B":
        return {'': load_fgm(tr, probe, 'brst' if burst else 'srvy')}
    if name == "Electric Field E":
        return {'': load_products(resolve('edp', probe, rate, 'dce', 'E', '', 'gse'), tr)['EDP']}
    species, _, what = name.rpartition(' ')
    quantity = {'Density': 'Number density', 'Velocity': 'Bulk velocity', 'Spectrogram': 'Energy spectrogram'}.get(what, what)
    dt = {'Ion': 'dis-moms', 'Electron': 'des-moms'}.get(species, '')
    data = load_products(resolve('fpi', probe, rate, dt, quantity, '', 'gse'), tr, errors)
    return {s: data[k] for k, s in (('DIS', 'i'), ('DES', 'e')) if k in data}


def _overview_data(probe: str, burst: bool, trange: tuple, panels: tuple):
    """Each panel is loaded once per spacecraft, resolution and interval and kept in the session."""
    from downloader import in_parallel
    cache = st.session_state.setdefault('overview_cache', {})
    store = cache.setdefault((probe, burst, trange), {})
    while len(cache) > 4:
        cache.pop(next(iter(cache)))
    def load(name):
        failed = []
        try:
            value = _overview_loader(name, probe, burst, list(trange), failed)
            return (value, failed) if any(has_values(d) for d in value.values()) else (None, [NoData("no valid values in this interval")])
        except LOAD_ERRORS as e:
            return None, [explained(e)]
    new = [name for name in panels if name not in store]
    store.update(zip(new, in_parallel(load, new)))
    out, errors = {}, []
    for name in panels:
        value, failed = store[name]
        if value is not None:
            out[name] = value
        errors += [e.about(name) for e in failed]
    return out, errors


def _retry_overview():
    for store in st.session_state.get('overview_cache', {}).values():
        for name in [n for n, (_, failed) in store.items() if failed]:
            del store[name]


def render_overview(datasets: dict, info: dict):
    import pandas as pd
    from plots import plot_stack, symbol, COMPONENT_COLORS
    if server_only(info):
        return
    loaded = [p for p, _ in info['contexts']]
    trange = info['contexts'][0][1]
    minutes = (pd.Timestamp(trange[1]) - pd.Timestamp(trange[0])).total_seconds() / 60
    bar = control_row()
    first = loaded[current.position] if current.position < len(loaded) else "1234"[(int(loaded[0]) - 1 + current.position) % 4]
    probe = bar.selectbox("Spacecraft", ["1", "2", "3", "4"], index="1234".index(first), key=widget_key("ov_probe"),
                          format_func=craft, help="Any spacecraft, also one that is not loaded", width=130)
    res = bar.segmented_control("Resolution", ["Survey", "Burst"], default="Burst" if minutes <= 15 else "Survey",
                                key=widget_key("ov_res"), required=True,
                                help="Burst: FGM 128/s, EDP 8192/s, FPI 0.15 s (ions) and 0.03 s (electrons), only in burst "
                                     "intervals. Survey: FGM 16/s, EDP 32/s, FPI 4.5 s.")
    panels = bar.pills("Panels", _OVERVIEW_PANELS, selection_mode="multi", default=_OVERVIEW_DEFAULT, key=widget_key("ov_panels"))
    if not panels:
        st.caption("Pick at least one panel")
        return
    burst = res == "Burst"
    if minutes > 120 and burst:
        st.warning("Burst data over more than two hours means many large files; Survey is faster.")
    with st.spinner("Loading the overview panels"), timed("Overview"):
        data, errors = _overview_data(probe, burst, tuple(trange), tuple(p for p in _OVERVIEW_PANELS if p in panels))
    budget, out = max(3000, DRAWN_POINTS // 4), []
    for name, d in data.items():
        species, df = next(iter(d.items()))
        if name in ("Density", "Temperature"):
            traces = []
            for s, frame in d.items():
                col = 'N' if name == "Density" else 'T'
                sub = subsample(frame[['N']] if col == 'N' else scalar_temperature(frame).to_frame('T'), budget)
                traces.append((symbol(col, s), sub.index, sub[col].to_numpy(), '#000000' if s == 'i' else '#d62728'))
            out.append({'kind': 'lines', 'traces': traces, 'log': True,
                        'ytitle': "n<br>[cm⁻³]" if name == "Density" else "T<br>[eV]"})
        elif name.endswith("Spectrogram"):
            out.append(spectrogram_panel(name.split()[0], df))
        else:
            cols = _components_of(df) + (['Bt'] if 'Bt' in df else [])
            sub = subsample(df[cols], budget)
            letter = cols[0][0]
            out.append({'kind': 'lines', 'traces': [(symbol(c, species), sub.index, sub[c].to_numpy(), color)
                                                    for c, color in zip(cols, COMPONENT_COLORS)],
                        'ytitle': f"{letter}{f'<sub>{species}</sub>' if species else ''} GSE<br>"
                                  f"[{ {'B': 'nT', 'E': 'mV/m', 'V': 'km/s'}[letter]}]"})
    if errors:
        show_problem("Some panels are missing", errors, st.warning)
        st.button("Try Again", key="ov_again" + plot_suffix(), on_click=_retry_overview, help="Load the missing panels once more")
    if not out:
        return
    index = next(iter(next(iter(data.values())).values())).index
    show_figure(plot_stack(out, title=interval_title(probe, "Overview", '', title_span(pd.DataFrame(index=index), trange))),
                "event_overview", scope="/".join([probe, trange[0], res, *data]), label=f"{craft(probe)}, {res.lower()}")
    with details_area():
        show_notes(f"{craft(probe)}, FGM {'burst' if burst else 'survey'}, EDP and FPI {'burst' if burst else 'fast survey'} data: "
                   "moments and omnidirectional energy spectra (differential energy flux, keV/(cm² s sr keV)), GSE. T = (T∥ + "
                   "2T⊥)/3. Panels share the time axis. These products are loaded for the overview only; load them from the data "
                   "form to analyze them.")


def _components_of(df) -> list:
    return [c for c in df.columns if len(c) == 2 and c[1] in 'xyz']
