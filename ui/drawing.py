"""
Prepare data for a figure: fewer points, gaps, a uniform time grid, axis titles.
"""

import numpy as np
import streamlit as st

from errors import DataError

GRID_SAMPLES = 4_000_000     # on a uniform grid with its gaps, about 100 MB for a vector
DRAWN_POINTS = 100_000       # points per time-series plot; every time bin keeps its minimum and maximum


def _break_gaps(sub, full):
    """Insert one NaN row just after every data gap (step > 3 cadences) so lines are not drawn across it."""
    import pandas as pd
    t = full.index.values.astype('datetime64[ns]').astype('int64')
    if len(t) < 3:
        return sub
    d = np.diff(t)
    dt = np.median(d[:20_000])
    gaps = np.nonzero(d > 3 * dt)[0]
    if not len(gaps) or len(gaps) > 5000:
        return sub
    nan_rows = pd.DataFrame(np.nan, columns=sub.columns, index=pd.to_datetime(t[gaps] + d[gaps] // 2))
    return pd.concat([sub, nan_rows]).sort_index()


def _subsample_minmax(df, target_pts: int):
    """About target_pts rows for display, keeping each bucket's min and max so spikes survive."""
    n = len(df)
    if target_pts <= 0 or n <= target_pts:
        return df
    cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    n_buckets = max(1, target_pts // (2 * max(1, len(cols))))
    size = int(np.ceil(n / n_buckets))
    keep = [np.array([0, n - 1])]
    starts = np.arange(n_buckets) * size
    for c in cols:
        col = df[c].to_numpy()
        if col.dtype.kind != 'f':
            col = col.astype(np.float64)
        nan = np.isnan(col)
        buf = np.empty(n_buckets * size, dtype=col.dtype)
        buf[:n] = col
        buf[:n][nan] = np.inf
        buf[n:] = np.inf
        keep.append(starts + buf.reshape(n_buckets, size).argmin(axis=1))
        buf[:n][nan] = -np.inf
        buf[n:] = -np.inf
        keep.append(starts + buf.reshape(n_buckets, size).argmax(axis=1))
    idx = np.unique(np.clip(np.concatenate(keep), 0, n - 1))
    return df.iloc[idx]


def subsample(df, target_pts: int):
    return _break_gaps(_subsample_minmax(df, target_pts), df)


def subsampled(key, df, subsample_pts):
    cache_key = f"{key}_{subsample_pts}_{len(df)}"
    cache = st.session_state.setdefault('subsample_cache', {})
    if cache_key not in cache:
        cache[cache_key] = subsample(df, subsample_pts)
        while len(cache) > 16:
            cache.pop(next(iter(cache)))
    return cache[cache_key]


def on_uniform_grid(df, cols):
    """Columns on a uniform time grid at the median cadence, NaN in data gaps.
    Returns (times, values (n, len(cols)), dt seconds)."""
    import pandas as pd
    t_ns = df.index.values.astype('datetime64[ns]').astype('int64')
    dt = float(np.median(np.diff(t_ns[:20_000]))) / 1e9 if len(t_ns) > 1 else 1.0
    n = int(round((t_ns[-1] - t_ns[0]) / (dt * 1e9))) + 1
    if n > max(3 * len(t_ns) + 10, GRID_SAMPLES):
        raise DataError(f"the data fill only {100 * len(t_ns) / n:.2g} % of this interval, and the gaps are too long to "
                        "analyze it in one piece", "Load one stretch of data at a time, for example a single burst interval.")
    grid = np.full((n, len(cols)), np.nan)
    slot = np.clip(np.round((t_ns - t_ns[0]) / (dt * 1e9)).astype(np.int64), 0, n - 1)
    grid[slot] = df[cols].to_numpy(dtype=np.float64)
    return pd.to_datetime(t_ns[0] + np.arange(n) * dt * 1e9), grid, dt


def _two_lines(key: str) -> str:
    """Dataset name for an axis title; when long, what stands in parentheses goes on its own line."""
    return key.replace(' (', '<br>(', 1) if len(key) > 14 else key


def panel_title(name: str, coord: str, unit: str) -> str:
    """Axis title; the coordinates are left out when the name of the dataset has them already."""
    coord = f" {coord}" if coord and f"{coord})" not in name else ''
    name = name.replace('V_sc', 'V<sub>sc</sub>').replace('V_ExB', 'V<sub>E×B</sub>')
    return _two_lines(name) + coord + (f"<br>[{unit}]" if unit else "")


def spectrogram_panel(name, df):
    unit = df.attrs.get('energy_unit', 'keV')
    return {'kind': 'spectrogram', 'df': df, 'unit': df.attrs.get('unit', ''), 'energy_unit': unit,
            'label': df.attrs.get('label', 'Flux'), 'ytitle': f"{_two_lines(name)}<br>E [{unit}]"}


@st.cache_resource(show_spinner=False)
def earth_image() -> str:
    """assets/earth.png mirrored so the day side faces left (+X on a reversed axis), as a data URI."""
    import base64
    import io
    from pathlib import Path
    from PIL import Image, ImageOps
    path = Path(__file__).parents[1] / 'assets' / 'earth.png'
    if not path.exists():
        return ''
    im = ImageOps.mirror(Image.open(path).convert('RGBA')).resize((160, 160), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
