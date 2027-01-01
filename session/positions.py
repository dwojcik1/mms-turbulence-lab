"""
Positions of the spacecraft: the formation, the region of space and the solar wind upstream.
"""

import numpy as np
import streamlit as st

from catalog import resolve
from errors import NoData
from physics import R_E_KM as R_E
from session.loading import or_none
from session.request import TIME_FORMAT


@st.cache_data(show_spinner=False, ttl=3600)
def formation_geometry(trange: tuple):
    """Shape of the tetrahedron over the interval, and its center in R_E, from MEC positions."""
    import pandas as pd
    from downloader import in_parallel, load_product
    from physics import tetrahedron_geometry
    wide = [(pd.Timestamp(t) + pd.Timedelta(minutes=m)).strftime(TIME_FORMAT) for t, m in zip(trange, (-1, 1))]   # one position in 30 s
    pos = in_parallel(lambda p: load_product(resolve('mec', p, 'srvy', 'epht89q', 'Position', '', 'gse')[0], wide), "1234")
    idx = pos[0].index
    arr = np.stack([df[['X', 'Y', 'Z']].reindex(idx, method='nearest', tolerance=pd.Timedelta(seconds=45)).to_numpy()
                    for df in pos], axis=1)
    ok = np.all(np.isfinite(arr), axis=(1, 2))
    if not ok.any():
        raise NoData("the four spacecraft have no positions (MEC) at common times")
    return pd.DataFrame(tetrahedron_geometry(arr[ok]), index=idx[ok]), arr[ok].mean(axis=(0, 1)) / R_E


ORBIT_PAD_H = 16  # hours of orbit shown either side of the interval


def mec_positions(trange: tuple, probe: str) -> list:
    """MEC positions of one spacecraft around the interval, in R_E: [GSE, GSM]."""
    import pandas as pd
    from downloader import in_parallel, load_product
    hours = pd.Timedelta(hours=ORBIT_PAD_H)
    wide = [(pd.Timestamp(trange[0]) - hours).strftime(TIME_FORMAT), (pd.Timestamp(trange[1]) + hours).strftime(TIME_FORMAT)]
    return [df[['X', 'Y', 'Z']] / R_E for df in in_parallel(
        lambda c: load_product(resolve('mec', probe, 'srvy', 'epht89q', 'Position', '', c)[0], wide), ('gse', 'gsm'))]


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _context_inputs(probe: str, trange: tuple):
    """OMNI around the interval and the positions (GSE, GSM) of one spacecraft."""
    import pandas as pd
    from downloader import in_parallel, load_omni
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    pad = max(pd.Timedelta(hours=2), t1 - t0)
    omni, positions = in_parallel(lambda load: load(), (
        lambda: load_omni((t0 - pad).to_pydatetime(), (t1 + pad).to_pydatetime()), lambda: or_none(mec_positions, trange, probe)))
    return omni, *(positions or mec_positions(trange, probe))


def _upstream_at(omni, index):
    """OMNI interpolated to the given times; short gaps (up to 10 min) are bridged."""
    if omni.empty:
        return omni.reindex(index)
    o = omni.interpolate(method='time', limit=10, limit_area='inside')
    return o.reindex(o.index.union(index)).interpolate(method='time', limit_area='inside').reindex(index)


def region_result(probe, trange):
    import pandas as pd
    from physics import classify_region, FAIRFIELD_BS_NOSE
    omni, gse, gsm = _context_inputs(probe, tuple(trange))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    sel = (gse.index >= t0 - pd.Timedelta(seconds=45)) & (gse.index <= t1 + pd.Timedelta(seconds=45))
    g, m = gse[sel], gsm.reindex(gse.index[sel], method='nearest', tolerance=pd.Timedelta(seconds=20))
    if g.empty:
        raise NoData("no positions (MEC) in this interval")
    up = _upstream_at(omni, g.index)
    nominal = bool(up[['Pdyn', 'Bz_GSM']].isna().all().any())
    if nominal:
        up['Pdyn'], up['Bz_GSM'], up['BSN_x'] = 2.0, 0.0, np.nan
    for c in ('Pdyn', 'Bz_GSM', 'BSN_x'):
        up[c] = up[c].fillna(up[c].median())
    nose = np.hypot(np.hypot(up['BSN_x'], up['BSN_y'].fillna(0)), up['BSN_z'].fillna(0)).to_numpy()
    if nominal or not np.isfinite(nose).any():
        nose = np.full(len(up), FAIRFIELD_BS_NOSE)
    res = classify_region(g.to_numpy(), m.to_numpy(), up['Pdyn'].to_numpy(), up['Bz_GSM'].to_numpy(), nose)
    return dict(omni=omni, gse=gse, gsm=gsm, times=g.index, up=up, nose=nose, nominal=nominal, **res)


def most_common(values) -> str:
    vals, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return str(vals[np.argmax(counts)]) if len(vals) else ''


def region_label(probe: str, trange: tuple) -> str:
    """Short region label of the loaded interval if computed already this session, else ''."""
    res = st.session_state.get('region_cache', {}).get((probe, tuple(trange)))
    if not res:
        return ''
    near = most_common(res['near'])
    return most_common(res['region']) + (f", near the {near}" if near else '')
