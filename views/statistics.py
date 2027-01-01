"""
Data Quality and Statistics.
"""

import numpy as np
import streamlit as st

from errors import DataError
from physics import R_E_KM as R_E
from session.request import request_summary
from ui.controls import page_head
from ui.datasets import (cadence_of, col_name, interval_statistics, is_position, line_datasets, valid_datasets,
                         vector_components)
from ui.plot_pages import PAGE_TITLES
from ui.text import duration_text


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _vector_stats(values: np.ndarray, dt: float):
    from physics import vector_statistics
    return vector_statistics(values, dt)


def render_summary_analysis(datasets: dict, info: dict):
    import pandas as pd
    from physics import data_quality
    menu = page_head(PAGE_TITLES['render_summary_analysis'])
    tables = {}
    valid = valid_datasets(datasets)
    st.markdown("## Data Coverage")
    rows = []
    for k, df in valid.items():
        q = data_quality(df.index.values)
        nan = float(np.mean(~np.isfinite(df.to_numpy(dtype=np.float64)))) if df.size else 0.0
        rows.append({'Dataset': k, 'Samples': f"{len(df):,}",
                     'Cadence': f"{q['dt']:.4g} s" if q['dt'] >= 0.01 else f"{1 / q['dt']:.4g} /s",
                     'Duration': duration_text(df.index[0], df.index[-1]) or f"{q['duration']:.3g} s",
                     'Coverage': f"{100 * q['coverage']:.1f} %", 'Gaps': q['gaps'],
                     'Longest gap': f"{q.get('longest_gap', 0):.3g} s", 'Missing values': f"{100 * nan:.2f} %"})
    tables["Data Coverage"] = pd.DataFrame(rows)
    st.dataframe(tables["Data Coverage"], hide_index=True, width="stretch")
    st.caption("A gap is a step longer than 1.5 times the median cadence. Coverage is the fraction of the "
               "interval with data.")

    vectors = {k: df for k, df in line_datasets(valid).items() if len(vector_components(df)) == 3 and not is_position(df)}
    if vectors:
        st.markdown("## Fluctuations of Vector Fields")
        rows = []
        for k, df in vectors.items():
            s = _vector_stats(np.ascontiguousarray(df[vector_components(df)].to_numpy(dtype=np.float64)), cadence_of(df))
            if not s:
                continue
            unit, known = df.attrs.get('unit', ''), np.isfinite(s['tau_c'])
            rows.append({'Dataset': k, 'Mean |⟨x⟩|': f"{s['mean']:.4g} {unit}", 'δ RMS': f"{s['rms']:.4g} {unit}",
                         'δ / |⟨x⟩|': f"{s['rms'] / s['mean']:.3g}" if s['mean'] else "n/a",
                         'Variance ratios λ₁/λ₂, λ₂/λ₃': f"{s['l12']:.2g}, {s['l23']:.2g}",
                         'Min. variance vs mean': f"{s['angle']:.0f}°",
                         'τ_c': f"{s['tau_c']:.3g} s" if known else "> interval",
                         'T / τ_c': f"{s['duration'] / s['tau_c']:.0f}" if known else "< 1",
                         'Mean drift / δ': f"{s['drift']:.2f}"})
        tables["Fluctuations of Vector Fields"] = pd.DataFrame(rows)
        st.dataframe(tables["Fluctuations of Vector Fields"], hide_index=True, width="stretch")
        st.caption("x is the vector of each dataset. δ RMS = √(trace of the covariance). Variance ratios come from the "
                   "covariance eigenvalues λ₁ ≥ λ₂ ≥ λ₃ (minimum variance analysis); the angle is between the minimum-variance direction "
                   "and the mean. τ_c: correlation time (autocorrelation 1/e). T/τ_c counts independent samples. "
                   "Mean drift / δ compares the means of the two halves; above about 0.5 the interval is not "
                   "stationary.")

    for k in [k for k in valid if is_position(valid[k])]:
        pos = valid[k].median() / R_E
        st.caption(f"Median position, {k}: X = {pos['X']:.1f}, Y = {pos['Y']:.1f}, Z = {pos['Z']:.1f} R_E "
                   f"({valid[k].attrs.get('coord', '')}), R = {pos['R']:.1f} R_E")

    st.markdown("## Variables")
    rows = []
    for k, df in line_datasets(valid).items():
        dt = cadence_of(df)
        for c in df.columns:
            try:
                s = interval_statistics(np.ascontiguousarray(df[c].to_numpy(dtype=np.float64)), dt)
            except DataError:           # fewer than four samples
                continue
            rows.append({'Dataset': k, 'Variable': col_name(c), 'Unit': df.attrs.get('unit', ''),
                         'Mean': f"{s['mean']:.4g}", 'σ': f"{s['std']:.4g}", 'Min': f"{s['min']:.4g}",
                         'Max': f"{s['max']:.4g}", 'Skewness': f"{s['skewness']:.2f}", 'Flatness': f"{s['flatness']:.2f}",
                         'τ_c [s]': f"{s['tau_c']:.3g}" if np.isfinite(s['tau_c']) else "> interval"})
    if rows:
        tables["Variables"] = pd.DataFrame(rows)
        st.dataframe(tables["Variables"], hide_index=True, width="stretch")

    if spectra := {k: df for k, df in valid.items() if df.attrs.get('kind') == 'spectrogram'}:
        st.markdown("## Energy Spectrograms")
        rows = []
        for k, df in spectra.items():
            e = df.attrs.get('energies') or [np.nan]
            rows.append({'Dataset': k, 'Spectra': f"{len(df):,}", 'Channels': df.shape[1],
                         'Energy range': f"{np.nanmin(e):.3g} – {np.nanmax(e):.3g} {df.attrs.get('energy_unit', '')}",
                         'Cadence': f"{cadence_of(df):.3g} s", 'Unit': df.attrs.get('unit', '')})
        tables["Energy Spectrograms"] = pd.DataFrame(rows)
        st.dataframe(tables["Energy Spectrograms"], hide_index=True, width="stretch")
    _download_tables(menu, tables)


def _download_tables(place, tables: dict):
    """One button with a list: each table as CSV, or all of them in one file with a section for each."""
    from export import tables_csv
    about = ", ".join(x for x in request_summary(st.session_state.request, st.session_state.download_info.get('loaded')) if x)
    with place.popover("Download", icon=":material/download:", key="summary_download"):
        with st.container(key="download_list", gap=None):
            for name, table in tables.items():
                st.download_button(name, table.to_csv(index=False), f"mms_{name.lower().replace(' ', '_')}.csv",
                                   "text/csv", on_click="ignore", width="stretch", type="tertiary", key=f"dl_{name}")
        st.download_button("All Tables Together", tables_csv(tables, about), "mms_interval_tables.csv", "text/csv",
                           on_click="ignore", width="stretch", key="dl_all")
