"""
Plasma parameters of the interval from FGM and FPI data, used by several pages.
"""

import numpy as np
import streamlit as st

from catalog import resolve
from errors import LOAD_ERRORS, combined, explained, NoData

FPI_RATES = {'fast': "fast survey", 'brst': "burst"}


def scalar_temperature(df):
    return (df['T_par'] + 2 * df['T_perp']) / 3


def _moment_products(probe: str, rate: str) -> list:
    """FPI products behind the plasma parameters: ion and electron density and temperature, ion velocity."""
    return [resolve('fpi', probe, rate, '', 'Number density'), resolve('fpi', probe, rate, '', 'Temperature'),
            resolve('fpi', probe, rate, 'dis-moms', 'Bulk velocity', '', 'gse')]


def fpi_moments(probe: str, rate: str, trange: tuple):
    """(density, temperature, ion velocity) of FPI: the first two as {'DIS': series, 'DES': series}."""
    from downloader import in_parallel, load_products
    n, t, v = in_parallel(lambda products: load_products(products, list(trange)), _moment_products(probe, rate))
    if not {'DIS', 'DES'} <= set(n) or not {'DIS', 'DES'} <= set(t):
        raise NoData("ion or electron moments are missing")
    return {s: n[s]['N'] for s in n}, {s: scalar_temperature(t[s]) for s in t}, v['DIS']


@st.cache_data(show_spinner=False, ttl=3600)
def _plasma_inputs(probe: str, trange: tuple):
    """Interval medians of |B| (FGM survey) and FPI moments (fast survey, else burst)."""
    from downloader import load_fgm
    fgm = load_fgm(list(trange), probe)
    errors = []
    for rate, word in FPI_RATES.items():
        try:
            n, t, v = fpi_moments(probe, rate, trange)
        except LOAD_ERRORS as e:
            errors.append(explained(e, word))
            continue
        med = lambda x: float(np.nanmedian(x))
        return dict(b=med(fgm['Bt']), n_i=med(n['DIS']), n_e=med(n['DES']), t_i=med(t['DIS']), t_e=med(t['DES']),
                    v=med(v['Vt']), v_vec=np.nanmean(v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), axis=0),
                    b_vec=np.nanmean(fgm[['Bx', 'By', 'Bz']].to_numpy(dtype=float), axis=0), rate=rate,
                    source=f"FGM survey and FPI {word} moments")
    raise combined(errors, "no FPI moments for this interval")


def plasma_params(info, compute: bool = False):
    """Plasma parameters of the loaded interval if computed already (or compute=True), else None."""
    from physics import plasma_parameters
    probe, trange = info.get('probe'), info.get('trange')
    if not probe or not trange:
        return None
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('plasma_params', {})
    if key not in store and compute:
        store[key] = _plasma_inputs(probe, tuple(trange))
    if key not in store:
        return None
    inp = store[key]
    return inp, plasma_parameters(inp['b'], inp['n_i'], inp['n_e'], inp['t_i'], inp['t_e'], inp['v'])


def mean_over(index, df) -> np.ndarray:
    """Means of a faster series over the samples of a slower one (edges half-way between them, and not beyond half a
    cadence next to a gap)."""
    t = index.values.astype('datetime64[ns]').astype('int64')
    edges = np.concatenate([[t[0] - (t[1] - t[0]) / 2], (t[1:] + t[:-1]) / 2, [t[-1] + (t[-1] - t[-2]) / 2]])
    fast = df.index.values.astype('datetime64[ns]').astype('int64')
    slot = np.searchsorted(edges, fast) - 1
    v = df.to_numpy(dtype=float)
    ok = (slot >= 0) & (slot < len(t)) & np.all(np.isfinite(v), axis=1)
    ok &= np.abs(fast - t[np.clip(slot, 0, len(t) - 1)]) <= 0.75 * np.median(np.diff(t))
    count = np.bincount(slot[ok], minlength=len(t)).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.column_stack([np.bincount(slot[ok], weights=v[ok, j], minlength=len(t))
                                for j in range(v.shape[1])]) / count[:, None]


def known_plasma(info):
    """Plasma parameters of the interval, computed right away when their data are on this server already."""
    from downloader import plasma_data_cached
    if (done := plasma_params(info)) or not info.get('probe') or not info.get('trange'):
        return done
    probe, trange = info['probe'], list(info['trange'])
    failed = st.session_state.setdefault('plasma_failed', set())
    if (probe, *trange) in failed or not plasma_data_cached(
            [p for group in _moment_products(probe, 'fast') for p in group], trange, probe):
        return None
    try:
        return plasma_params(info, compute=True)
    except LOAD_ERRORS:
        failed.add((probe, *trange))
        return None
