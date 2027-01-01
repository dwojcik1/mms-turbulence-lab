"""
Time Series.
"""

import streamlit as st

from catalog import craft, crafts
from errors import LOAD_ERRORS, explained
from session.positions import formation_geometry
from ui.controls import control_row, page_head
from ui.datasets import column_symbol, coord_of, dataset_line, interval_title, title_span, valid_datasets
from ui.drawing import DRAWN_POINTS, panel_title, spectrogram_panel, subsampled
from ui.messages import show_problem
from ui.plot_pages import PAGE_TITLES
from ui.plot_state import show_figure, show_notes, widget_key
from ui.text import table_html


def _stack_title(frames: list) -> str:
    who = crafts(df.attrs.get('probe') for df in frames)
    return " | ".join(x for x in (who, interval_title('', '', '', title_span(max(frames, key=len)))) if x)


def _line_panel(key, df, subsample_pts):
    from plots import curves
    plot_df = subsampled(key, df, subsample_pts)
    traces = [(name, plot_df.index, plot_df[c].to_numpy(), color) for name, c, color in curves(df)]
    return {'kind': 'lines', 'traces': traces, 'ytitle': panel_title(key, coord_of(df), df.attrs.get('unit', ''))}


def _overlay_panels(datasets: dict, subsample_pts: int) -> list:
    """Same product on several spacecraft: one panel per component, the spacecraft in their usual colors."""
    from plots import PROBE_COLORS
    groups = {}
    for k, df in datasets.items():
        groups.setdefault(k.split(' (MMS ')[0], []).append((k, df))
    panels = []
    for base, members in groups.items():
        first = members[0][1]
        if first.attrs.get('kind') == 'spectrogram':
            panels += [spectrogram_panel(f"{base} ({craft(df.attrs['probe'])})", df) for _, df in members]
            continue
        # 'FGM B (burst)' and the column Bx give 'FGM Bx (burst)'
        stem, _, tag = base.partition(' (')
        stem = stem.removesuffix(f" {first.attrs.get('label', '')}")
        for col in first.columns:
            traces = []
            for k, df in members:
                if col in df:
                    sub = subsampled(k, df, subsample_pts)
                    traces.append((craft(df.attrs['probe']), sub.index, sub[col].to_numpy(), PROBE_COLORS[df.attrs['probe']]))
            panels.append({'kind': 'lines', 'traces': traces, 'ytitle': panel_title(
                f"{stem} {column_symbol(first, col)}{f' ({tag}' if tag else ''}", coord_of(first, col), first.attrs.get('unit', ''))})
    return panels


def render_time_series_analysis(datasets: dict, info: dict):
    from plots import curves, plot_time_series, plot_stack, plot_spectrogram
    S = st.session_state
    page_head(PAGE_TITLES['render_time_series_analysis'])
    valid = valid_datasets(datasets)
    if not valid:
        st.info("The loaded file has no time series this app can draw.")
        return
    layout = "Separate"
    if len(valid) > 1:
        names = list(valid)
        if widget_key("ts_panels") in S:         # forget datasets that are no longer loaded
            S[widget_key("ts_panels")] = [k for k in S[widget_key("ts_panels")] if k in names] or names
        bar = control_row()
        chosen = bar.multiselect("Panels", names, default=names, key=widget_key("ts_panels"),
                                 help="Drawn one under another in the order of this list. To move a panel to the end, "
                                      "remove it and choose it again.")
        if not chosen:
            st.caption("Choose at least one panel")
            return
        valid = {k: valid[k] for k in chosen}
        several = len({df.attrs.get('probe') for df in valid.values()}) > 1
        layouts = (["Spacecraft Overlay"] if several else []) + ["One Figure", "Separate"]
        if S.get(widget_key("ts_layout")) not in layouts:
            S[widget_key("ts_layout")] = layouts[0]
        layout = bar.segmented_control("Layout", layouts, key=widget_key("ts_layout"), required=True)
    if layout != "Separate":
        budget = max(2000, DRAWN_POINTS // len(valid))
        overlay = layout == "Spacecraft Overlay"
        panels = _overlay_panels(valid, budget) if overlay else \
            [spectrogram_panel(k, df) if df.attrs.get('kind') == 'spectrogram' else _line_panel(k, df, budget)
             for k, df in valid.items()]
        fig = plot_stack(panels, title=_stack_title(list(valid.values())), panel_height=300 if len(panels) == 1 else 170)
        show_figure(fig, "spacecraft" if overlay else "stack", scope='/'.join(valid))
        st.caption("All panels share the time axis: zoom one and the others follow. "
                   "Click a legend item to show or hide it; double-click to reset.")
        show_notes("  \n".join(f"{k}: {dataset_line(k, df, info)}" for k, df in valid.items()), "About These Data")
        if overlay:
            _render_formation(tuple(info['trange']))
        return
    for key, df in valid.items():
        probe = df.attrs.get('probe')
        if df.attrs.get('kind') == 'spectrogram':
            show_figure(plot_spectrogram(df, interval_title(probe, key, '', title_span(df))), f"spec_{key}")
            st.caption(f"{dataset_line(key, df, info)}, {df.shape[1]} energy channels. Color is log₁₀ "
                       f"{df.attrs.get('label', 'flux').lower()} [{df.attrs.get('unit', '')}]{_SPECTRUM_NOTES.get(key.split()[0], '')}. "
                       "The PSD page treats each channel as a variable.")
            continue
        plot_df = subsampled(key, df, DRAWN_POINTS)
        ytitle = panel_title(key, coord_of(df), df.attrs.get('unit', ''))
        show_figure(plot_time_series(plot_df, curves(df), ytitle, interval_title(probe, key, coord_of(df), title_span(df))), f"ts_{key}")
        st.caption(f"{dataset_line(key, df, info)}{f', {coord_of(df)}' if coord_of(df) else ''}, {len(plot_df):,} points drawn")


_OMNIDIRECTIONAL = ", omnidirectional: the mean over the working telescopes"
_SPECTRUM_NOTES = {'FEEPS': _OMNIDIRECTIONAL + ", without sunlit sectors, the integral channel and a flat-field correction",
                   'EIS': _OMNIDIRECTIONAL, 'HPCA': ", the mean over the 16 polar anodes"}


def _render_formation(trange: tuple):
    st.markdown("## Formation")
    try:
        with st.spinner("Loading the positions of the four spacecraft"):
            geo, center = formation_geometry(trange)
    except LOAD_ERRORS as e:
        show_problem("The shape of the formation is not available", explained(e), st.warning)
        return
    med = geo.median()
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(table_html([
        ("Mean separation", f"{med['mean_sep']:.1f} km"),
        ("Shortest, longest pair", f"{geo['min_sep'].min():.0f}, {geo['max_sep'].max():.0f} km"),
        ("Quality factor Q", f"{med['q_rr']:.2f}"),
        ("Elongation E, planarity P", f"{med['elongation']:.2f}, {med['planarity']:.2f}"),
        ("Center GSE", f"{', '.join(f'{x:.1f}' for x in center)} R<sub>E</sub>")]), unsafe_allow_html=True)
    c2.caption("Medians over the interval from MEC positions (30 s). Q = (V / V_regular)^(1/3) compares the tetrahedron "
               "with a regular one of the same mean edge: 1 is regular, and below about 0.6 curlometer and gradient "
               "estimates degrade. E = 1 − b/a and P = 1 − c/b come from the semi-axes a ≥ b ≥ c of the volumetric tensor "
               "(Robert et al. 1998); both are 0 for a regular tetrahedron.")
