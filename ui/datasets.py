"""
What a loaded dataset is: its kind, components, units and names for titles, legends and buttons.
"""

import re

import numpy as np
import streamlit as st

from catalog import RATE_WORDS, craft

_MAGNITUDES = ('bt', 'et', 'vt', 'r', 'magnitude')


def is_magnitude(df, col) -> bool:
    return df.attrs.get('kind') == 'vector' and str(col).lower() in _MAGNITUDES


def is_position(df) -> bool:
    return df.attrs.get('instrument') == 'MEC' and df.attrs.get('label') == 'R'


def dataset_info(df, info: dict) -> dict:
    """Probe and interval of one dataset (none for an uploaded file)."""
    return {'probe': df.attrs.get('probe', ''), 'trange': df.attrs.get('trange'), 'file': info.get('file')}


def interval_title(probe, label, coord, index) -> str:
    a, b = index[0], index[-1]
    when = (a.strftime('%d %B %Y'), f"{a:%H:%M:%S} – {b:%H:%M:%S}") if a.date() == b.date() else \
        (f"{a:%d %b %Y %H:%M} – {b:%d %b %Y %H:%M}",)
    return " | ".join(p for p in (craft(probe), label, coord, *when) if p)


def title_span(df, tr=None) -> list:
    """First and last time for a title: the requested interval where the data fill it to within 1 % or 10 s."""
    import pandas as pd
    a, b = df.index[0], df.index[-1]
    if tr := tr or df.attrs.get('trange'):
        a0, b0 = (pd.Timestamp(t) for t in tr)
        near = max(pd.Timedelta(seconds=10), (b0 - a0) / 100)
        a, b = a0 if abs(a - a0) <= near else a, b0 if abs(b - b0) <= near else b
    return [a, b]


def psd_unit(unit: str) -> str:
    if not unit:
        return "a.u."
    return f"{unit}²/Hz" if unit.isalpha() else f"({unit})²/Hz"


def cadence_of(df) -> float:
    return float(np.median(np.diff(df.index.values[:20_000]).astype('int64')) / 1e9) if len(df) > 1 else float('nan')


def coord_of(df, col=None) -> str:
    """Coordinate system for a title: none for scalars and magnitudes."""
    return df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not (col and is_magnitude(df, col)) else ''


def dataset_line(key, df, info) -> str:
    """One line about a dataset: spacecraft, instrument, rate, level, cadence, samples."""
    a, dt = df.attrs, cadence_of(df)
    cadence = f"{1 / dt:.4g} samples/s" if 0 < dt <= 1 else f"one sample every {dt:.3g} s"
    if a.get('instrument') == 'CDF':
        return f"{key} from {info.get('file', 'the uploaded file')}, {cadence}, {len(df):,} samples"
    return (f"{craft(a.get('probe'))}, {a.get('instrument', '')} {RATE_WORDS.get(a.get('rate'), '')}, level "
            f"{a.get('level', '').upper()}, {cadence}, {len(df):,} samples")


def valid_datasets(datasets: dict) -> dict:
    import pandas as pd
    return {k: v for k, v in datasets.items() if isinstance(v, pd.DataFrame) and not v.empty}


def line_datasets(datasets: dict) -> dict:
    return {k: v for k, v in valid_datasets(datasets).items() if v.attrs.get('kind') != 'spectrogram'}


def series_datasets(datasets: dict) -> dict:
    """Time series to analyze, without positions; fields first."""
    lines = {k: v for k, v in line_datasets(datasets).items() if not is_position(v)}
    return {k: lines[k] for k in sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))}


def vector_components(df) -> list:
    """Vector components, without the magnitude."""
    return [c for c in df.columns if not is_magnitude(df, c)][:3] if df.attrs.get('kind') == 'vector' else []


_MATH = {'bt': '|B|', 'et': '|E|', 'vt': '|V|'}


def col_name(col) -> str:
    return _MATH.get(str(col).lower(), str(col))


def column_symbol(df, col) -> str:
    """Name of a column in a legend, with real subscripts."""
    from plots import symbol
    return symbol(col, df.attrs.get('species', ''))


def var_label(df, col) -> str:
    a = df.attrs
    if col != "Trace":
        return column_symbol(df, col)
    label = 'V<sub>E×B</sub>' if a.get('label') == 'V_ExB' else a.get('label') or 'the vector'
    return f"trace of {label}" + (f"<sub>{a['species']}</sub>" if a.get('species') else "")


def source_name(key, df) -> str:
    """Instrument for a title, or the variable of an uploaded file."""
    return key if df.attrs.get('instrument') == 'CDF' else df.attrs.get('instrument', key)


def button_name(df, col) -> str:
    """Name of a variable on a selector button, set as math: B<sub>x</sub> -> $B_{x}$."""
    if col == "Trace":
        return "Trace (sum of components)"
    if col == "Vector":
        return "Vector (all components)"
    name = column_symbol(df, col)
    if '<sub>' not in name:
        return f"${name}$" if name.startswith('|') else name.replace('_', '\\_')
    name = name.replace('∥', '\\parallel').replace('⊥', '\\perp')
    name = re.sub('⁺+', lambda m: f"^{{{'+' * len(m.group())}}}", name)
    return "$" + re.sub(r'<sub>(.*?)</sub>', r'_{\1}', name) + "$"


def variable_order(df, extra: str = '') -> list:
    """Magnitude first, then the components, then the sum over the components."""
    cols = list(df.columns)
    first = [c for c in cols if is_magnitude(df, c)]
    return first + [c for c in cols if c not in first] + ([extra] if extra and len(vector_components(df)) >= 2 else [])


@st.cache_data(show_spinner=False, ttl=3600, max_entries=128)
def interval_statistics(values: np.ndarray, dt: float):
    from physics import extended_statistics
    return extended_statistics(values, dt)
