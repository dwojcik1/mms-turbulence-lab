"""
MMS Turbulence Lab
==================
Turbulence diagnostics for data of NASA's Magnetospheric Multiscale mission in the browser.
"""

import re
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import date

import streamlit as st

# MUST be the first Streamlit command
st.set_page_config(page_title="MMS Turbulence Lab", page_icon="assets/favicon.png", layout="wide",
                   initial_sidebar_state="expanded")

import numpy as np

import figure_settings
from catalog import INSTRUMENTS, SPECIES_LABELS, RATE_LABELS, coords_for, quantities_for, resolve
from palettes import DEFAULT_PALETTE, PALETTE_HELP, PALETTE_NAMES, swatch_html
from physics import R_E_KM as R_E, compute_psd_welch
from styles import apply_custom_css

APP_NAME = "MMS Turbulence Lab"
DRAWN_POINTS = 100_000       # points per time-series plot; every time bin keeps its minimum and maximum


# ============================================================================
# Utilities
# ============================================================================

def _craft(probe) -> str:
    """'1' -> 'MMS 1'."""
    return f"MMS {probe}" if str(probe or '') in ('1', '2', '3', '4') else ''


def _crafts(probes) -> str:
    """'MMS 1 to 4', or the names one by one."""
    probes = sorted({str(p) for p in probes} - {''})
    return "MMS 1 to 4" if len(probes) == 4 else ", ".join(_craft(p) for p in probes)


@contextmanager
def _timed(label: str):
    if not st.session_state.get("perf_telemetry"):
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        st.caption(f"Timing: {label} {time.perf_counter() - start:.2f}s")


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


def _subsample_df(df, target_pts: int):
    return _break_gaps(_subsample_minmax(df, target_pts), df)


# A page can show several plots one under another. The page function runs once per plot with its own
# number, which goes into every widget key. This file runs afresh for every session and rerun (see also
# mms_data_slicer.py), so the globals are not shared between users.
_PLOT = 0
_POSITION = 0       # place of the plot on the page, from the top
_STAGE = None       # where the plots of the current page put their figures and details, see _Stage


def _suffix() -> str:
    return f"~{_PLOT}" if _PLOT else ""


def _k(name: str) -> str:
    """Key of a widget of the current plot. Its value is kept while other pages are shown."""
    S = st.session_state
    S.setdefault('_page_keys', set()).add(name + _suffix())
    if _STAGE is not None:
        S.setdefault('_names_of', {}).setdefault(_STAGE.page, set()).add(name)
    return name + _suffix()


class _Stage:
    """Collects the figures of all plots of a page and draws them as one figure per kind."""

    def __init__(self, page: str, body, details: dict, under: dict):
        self.page, self.body, self.details, self.under = page, body, details, under
        self.slots, self.figures = {}, {}

    def slot(self, key: str, column):
        """Place of a figure on the page; column = (i, n) puts figures side by side."""
        if key not in self.slots:
            if column is None:
                self.slots[key] = self.body.container()
            else:
                i, n = column
                if 'columns' not in self.slots:
                    self.slots['columns'] = self.body.columns(n, gap="small")
                self.slots[key] = self.slots['columns'][i].container()
        return self.slots[key]

    def draw(self, scroll_to=None):
        """Draw everything; scroll_to is the place of the plot the user asked to see."""
        from plots import align_plans, combine_figures, layout_plan
        plans = {k: layout_plan([p_['fig'] for p_ in plots], [p_['label'] for p_ in plots])
                 for k, plots in self.figures.items()}
        align_plans([plans[k] for k, plots in self.figures.items() if plots[0]['column'] is not None])
        for key, plots in self.figures.items():
            with self.slots[key]:
                drawn = figure_settings.show(combine_figures(*([p_[k] for p_ in plots] for k in ('fig', 'label', 'scope')),
                                                             plans[key]), key)
                if scroll_to is not None:
                    S = st.session_state
                    S['_jumps'] = S.get('_jumps', 0) + 1
                    figure_settings.scroll_to(*drawn, scroll_to, S['_jumps'])
                    scroll_to = None


def _show(fig, key: str, scope: str = '', column=None, label: str = '', alone: bool = False):
    """Draw a figure with the box to change it. On pages with several plots, figures with the same key are drawn
    as one. scope: what the figure shows; alone: draw it right here."""
    from plots import combine_figures
    if _STAGE is None or alone:
        figure_settings.show(combine_figures([fig], [label], [scope]), key + _suffix())
        return
    _STAGE.slot(key, column)
    _STAGE.figures.setdefault(key, []).append(dict(fig=fig, scope=scope, column=column,
                                                   label=label or scope.replace('/', ', ')))


def _details():
    """Where the tables and notes of the current plot go, below or beside the figure."""
    return _STAGE.details[_PLOT]


def _notes(text: str, title: str = "Method and Notes"):
    """Longer explanations, one click away."""
    page = _STAGE.page if _STAGE else "single"
    with st.expander(title, type="compact", key=f"quiet_{title}_{page}{_suffix()}"):
        st.caption(text)


def _period(df) -> str:
    a, b = df.index[0], df.index[-1]
    if a.date() == b.date():
        return f"between {a:%H:%M:%S} and {b:%H:%M:%S} UT on {a.day} {a:%B %Y}"
    return f"between {a:%d %B %Y %H:%M} and {b:%d %B %Y %H:%M} UT"


def _table_html(rows) -> str:
    return ("<table class='lab-stats'>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
            + "</table>")


def _duration_text(start, end) -> str:
    seconds = int((end - start).total_seconds())
    if seconds <= 0:
        return ""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return " ".join(p for p in (f"{h} h" if h else "", f"{m} min" if m else "", f"{s} s" if s else "") if p)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def cached_psd(data, times, fs: float = 0.0, longest: int = 16384):
    return compute_psd_welch(data, times, fs, longest)


# ============================================================================
# Requests, shareable links
# ============================================================================

PAGES = {}                         # filled in main(), so that any page can switch to another
MISSION_START = date(2015, 9, 1)   # first day of public science data
LINK_MAX_DAYS = 3                  # a longer linked interval waits for a press of the Load button
_FMT = '%Y-%m-%d %H:%M:%S'
_LINK_FMT = '%Y-%m-%dT%H:%M:%S'

# The request lives in the address, so a link or a reload reopens the same products, spacecraft, interval
# and page: ?sc=1&t0=...&t1=...&p=inst,rate,datatype,quantity,species,coord
_SPEC_FIELDS = ('inst', 'rate', 'datatype', 'quantity', 'species', 'coord')


def _go(page: str):
    st.switch_page(PAGES[page], query_params=_share_params() or None)


def _share_params() -> dict:
    req = st.session_state.get('request')
    if not st.session_state.get('data_loaded') or not req or not req['specs']:
        return {}
    return {'sc': req['probe'], 't0': req['trange'][0].replace(' ', 'T'), 't1': req['trange'][1].replace(' ', 'T'),
            'p': [",".join(str(sp.get(f) or '') for f in _SPEC_FIELDS) for sp in req['specs']]}


def _request_from_link():
    """The request in the address, or None. Raises ValueError for a malformed link."""
    from datetime import datetime
    qp = st.query_params
    if not {'sc', 't0', 't1', 'p'} <= set(qp.keys()):
        return None
    probe = qp.get('sc')
    if probe not in ('1', '2', '3', '4', 'all'):
        raise ValueError(f"unknown spacecraft '{probe}'")
    times = []
    for k in ('t0', 't1'):
        try:
            times.append(datetime.strptime(qp.get(k), _LINK_FMT))
        except ValueError:
            raise ValueError(f"'{qp.get(k)}' is not a time like 2015-10-16T13:05:30") from None
    t0, t1 = times
    if not t0 < t1:
        raise ValueError("the interval ends before it starts")
    if t0.date() < MISSION_START or t1.date() > date.today():
        raise ValueError(f"the interval must lie between {MISSION_START}, when the MMS data begin, and today")
    specs = []
    for item in qp.get_all('p'):
        parts = item.split(',')
        if len(parts) != len(_SPEC_FIELDS):
            raise ValueError(f"cannot read the product '{item}'")
        spec = dict(zip(_SPEC_FIELDS, parts))
        if not _spec_ok(spec):
            raise ValueError(f"unknown product '{item}'")
        if spec not in specs:
            specs.append(spec)
    return {'specs': specs, 'probe': probe, 'trange': [t0.strftime(_FMT), t1.strftime(_FMT)]}


def _spec_ok(spec: dict) -> bool:
    """Whether the form could have produced this product."""
    inst = INSTRUMENTS.get(spec['inst'])
    if inst is None or spec['rate'] not in inst.rates:
        return False
    datatypes = inst.rates[spec['rate']] + ([''] if spec['inst'] == 'fpi' else [])
    return (spec['datatype'] in datatypes
            and spec['quantity'] in (quantities_for(inst, spec['datatype'] or 'dis-moms') or [''])
            and spec['species'] in (inst.species.get(spec['datatype']) or [''])
            and spec['coord'] in (coords_for(inst, spec['quantity']) or ['']))


def _open_link():
    """Load the request in the address once per session, when nothing is loaded yet. A long
    interval only fills in the form: loading years of data would exhaust the server."""
    if st.session_state.get('data_loaded') or st.session_state.get('link_tried'):
        return
    st.session_state['link_tried'] = True
    from datetime import datetime, timedelta
    try:
        req = _request_from_link()
    except ValueError as e:
        st.session_state['link_error'] = f"The link could not be read: {e}"
        return
    if not req:
        return
    start, end = (datetime.strptime(t, _FMT) for t in req['trange'])
    if end - start > timedelta(days=LINK_MAX_DAYS):
        _fill_form(req)
        st.session_state['link_error'] = (f"The linked interval is {(end - start).days} days long, so it was not loaded "
                                          "by itself. The form is filled in: check the interval and the download "
                                          "size, then load it.")
        _go('load')
    with st.spinner("Loading the linked interval"):
        _restore_request(req)
    if st.session_state.get('request') != req:
        st.session_state['link_error'] = ("Could not load the linked interval: "
                                          + (st.session_state.pop('sidebar_error', '') or 'no data'))


def _sync_link():
    """Keep the address in step with the loaded request, so it can be copied and shared."""
    want = _share_params()
    if not want:
        if st.session_state.get('data_loaded') and 'p' in st.query_params:
            st.query_params.clear()     # an uploaded file has no link: drop that of the data before it
        return
    have = {k: (st.query_params.get_all(k) if k == 'p' else st.query_params.get(k)) for k in st.query_params.keys()}
    if have != want:
        st.query_params.from_dict(want)


def _share_link() -> str:
    from urllib.parse import urlencode
    base = (st.context.url or '').split('?')[0]
    return f"{base}?{urlencode(_share_params(), doseq=True)}"


def _when(trange) -> str:
    t0, t1 = trange
    n = 16 if t0[17:] == t1[17:] == '00' else 19      # seconds only when there are any
    return f"{t0[:n]} – {t1[11:n] if t0[:10] == t1[:10] else t1[:n]}"


def _request_summary(req: dict, loaded: list | None = None) -> tuple:
    """(products, spacecraft, time) of a request, or of the part of it that was loaded:
    loaded = [(spec, spacecraft), ...]."""
    if req.get('file'):
        return req['file'], '', ''
    loaded = loaded or [(sp, _probes(req['probe'])) for sp in req['specs']]
    probes = {p for _, ps in loaded for p in ps}
    products = " + ".join(_spec_label(sp) + ("" if len(ps) == len(probes) else f" ({_crafts(ps)} only)") for sp, ps in loaded)
    return products, _crafts(probes), _when(req['trange'])


def _probes(choice: str) -> list:
    return ["1", "2", "3", "4"] if choice == "all" else [choice]


def _spec_label(spec: dict) -> str:
    inst = INSTRUMENTS[spec['inst']]
    parts = [inst.short, RATE_LABELS.get(spec['rate'], spec['rate'].upper())]
    if spec['inst'] == 'fpi':
        parts.append({'': 'DIS + DES', 'dis-moms': 'DIS', 'des-moms': 'DES'}.get(spec['datatype'], spec['datatype']))
    elif spec['datatype'] and len(inst.rates.get(spec['rate'], [])) > 1:
        parts.append(spec['datatype'].upper())
    if spec['quantity'] and len(quantities_for(inst, spec['datatype'] or 'dis-moms')) > 1:
        parts.append(spec['quantity'])
    if spec['species'] and len(inst.species.get(spec['datatype'], [])) > 1:
        parts.append(SPECIES_LABELS.get(spec['species'], spec['species']))
    if spec['coord'] and len(coords_for(inst, spec['quantity'])) > 1:
        parts.append(spec['coord'].upper())
    return ", ".join(parts)


def _add_spec(spec: dict):
    extras = st.session_state.setdefault("extra_products", [])
    if spec not in extras:
        extras.append(dict(spec))


def _remove_spec(i: int):
    extras = st.session_state.get("extra_products", [])
    if 0 <= i < len(extras):
        extras.pop(i)


def _spec_sdc(spec: dict, probe: str) -> list:
    """SDC file specs behind one form selection on one spacecraft; 'subset' tells whether CDAWeb cuts the interval out
    of them, so that no whole file is downloaded."""
    cut = spec['rate'] != 'brst' and spec['inst'] != 'mec'
    if spec['inst'] == 'fgm':
        return [dict(probe=probe, instrument='fgm', rate=spec['rate'], level='l2', subset=cut)]
    return [dict(pr.sdc, subset=cut and bool(pr.cdaweb)) for pr in resolve(
        spec['inst'], probe, spec['rate'], spec['datatype'], spec['quantity'], spec['species'], spec['coord'] or 'gse')]


def _load_spec(spec: dict, probe: str, trange: list, errors: list) -> dict:
    """Load one form selection on one spacecraft: {key: DataFrame}. Parts that fail go to errors."""
    from downloader import load_fgm, load_products
    inst = INSTRUMENTS[spec['inst']]
    coord = spec['coord'] or 'gse'
    if spec['inst'] == 'fgm':
        datasets = {'FGM': load_fgm(trange, probe, spec['rate'], coord)}
    else:
        datasets = load_products(resolve(spec['inst'], probe, spec['rate'], spec['datatype'], spec['quantity'],
                                         spec['species'], coord), trange, errors)
    for k, df in list(datasets.items()):
        df.attrs.update(probe=probe, rate=spec['rate'], instrument=inst.short, level=inst.level, trange=tuple(trange),
                        species={'DIS': 'i', 'DES': 'e'}.get(k, k.partition(' ')[2] if inst.key == 'hpca' else ''))
        if not _has_values(df):
            errors.append(f"{k}: no {'counts' if df.attrs.get('kind') == 'spectrogram' else 'valid values'} in this interval")
            del datasets[k]
    return datasets


def _has_values(df) -> bool:
    """Any finite value, or for an energy spectrum any counts."""
    v = df.to_numpy()
    return bool((v > 0).any() if df.attrs.get('kind') == 'spectrogram' else np.isfinite(v).any())


_RATE_WORDS = {'brst': 'burst', 'srvy': 'survey', 'fast': 'fast survey', 'slow': 'slow survey'}


def _name_datasets(entries: list, with_label: bool, with_probe: bool) -> dict:
    """{name: DataFrame} for [(spec, spacecraft, key, DataFrame)]. When one name covers several
    products, the rate, coordinates or datatype that tell them apart are added: 'FGM B (burst) (MMS 1)'."""
    base = [f"{k} {df.attrs.get('label', '')}".strip() if with_label and df.attrs.get('kind') != 'spectrogram' else k
            for _, _, k, df in entries]
    tags = [(_RATE_WORDS.get(sp['rate'], sp['rate']), df.attrs.get('coord') or '', (sp['datatype'] or '').upper())
            for sp, _, _, df in entries]
    out = {}
    for (_, p, _, df), name, tag in zip(entries, base, tags):
        same = {t for n, t in zip(base, tags) if n == name}
        extra = [t for i, t in enumerate(tag) if t and len({x[i] for x in same}) > 1]
        out[name + (f" ({', '.join(extra)})" if extra else "") + (f" ({_craft(p)})" if with_probe else "")] = df
    return out


def _run_load(specs: list, probe_choice: str, trange: list, keep_settings: bool = False) -> list:
    """Load every product on every chosen spacecraft into the session. Returns the errors."""
    from downloader import in_parallel
    probes = _probes(probe_choice)
    entries, got, errors = [], [], []

    def load(job):
        failed = []
        try:
            return _load_spec(*job, trange, failed), failed
        except Exception as e:
            return {}, [str(e)]
    jobs = [(sp, p) for sp in specs for p in probes]
    with _timed("Download"):
        for (sp, p), (loaded, failed) in zip(jobs, in_parallel(load, jobs)):
            errors += [f"{_spec_label(sp)}{f', {_craft(p)}' if len(probes) > 1 else ''}: {e}" for e in failed]
            if not loaded:
                continue
            entries += [(sp, p, k, df) for k, df in loaded.items()]
            # Ions and electrons were asked for and only one of them came: name that one
            part = dict(sp, datatype=f"{next(iter(loaded)).lower()}-moms") \
                if sp['inst'] == 'fpi' and not sp['datatype'] and len(loaded) == 1 else dict(sp)
            ps = next((x[1] for x in got if x[0] == part), None)
            if ps is None:
                got.append((part, [p]))
            else:
                ps.append(p)
    if not entries:
        return errors or ["no data"]
    S = st.session_state
    S.data = _name_datasets(entries, with_label=len(specs) > 1, with_probe=len(probes) > 1)
    S.data_loaded, S.subsample_cache, S.load_warnings = True, {}, errors
    S.download_info = {'contexts': [(p, tuple(trange)) for p in sorted({p for _, ps in got for p in ps})],
                       'loaded': got, 'trange': list(trange),
                       'sdc': [f for sp, ps in got for p in ps for f in _spec_sdc(sp, p)]}
    req = {'specs': [dict(s) for s in specs], 'probe': probe_choice, 'trange': list(trange)}
    S.request = req
    S.history = ([req] + [h for h in S.get('history', []) if h != req])[:8]
    _forget_page_settings(time_only=keep_settings)
    return errors


def _forget_page_settings(time_only: bool = False):
    """New data: drop the limits on time axes, and unless the same products were only moved in time
    also the choices made on the analysis pages, whose defaults follow the data."""
    figure_settings.clear(time_only)
    if not time_only:
        for k in st.session_state.pop('_page_keys', set()):
            st.session_state.pop(k, None)
        for k in [k for k in st.session_state.keys() if str(k).startswith('plots_')]:
            del st.session_state[k]


def _shift_request(direction: int):
    """Load the same products for the previous (-1) or next (+1) window of the same length."""
    from datetime import datetime
    req = st.session_state.get('request')
    if not req:
        return
    t0, t1 = (datetime.strptime(t, _FMT) for t in req['trange'])
    d = (t1 - t0) * direction
    if (t0 + d).date() < MISSION_START or (t1 + d).date() > date.today():
        st.session_state['sidebar_error'] = (f"it starts before the MMS data begin, {MISSION_START}" if direction < 0
                                             else "it ends after today")
        return
    new = [(t0 + d).strftime(_FMT), (t1 + d).strftime(_FMT)]
    errors = _run_load(req['specs'], req['probe'], new, keep_settings=True)
    if st.session_state.get('request', {}).get('trange') != new:
        st.session_state['sidebar_error'] = "; ".join(errors)
    else:
        _set_form_time(new)


def _set_form_time(trange):
    from datetime import datetime
    a, b = (datetime.strptime(t, _FMT) for t in trange)
    st.session_state["start_date"], st.session_state["start_time"] = a.date(), a.time()
    st.session_state["end_date"], st.session_state["end_time"] = b.date(), b.time()


def _fill_form(req: dict):
    """Put a request into the data form."""
    specs = req['specs']
    st.session_state["extra_products"] = [dict(s) for s in specs[:-1]]
    last = specs[-1]
    st.session_state["inst_key"] = last['inst']
    st.session_state["probe"] = req['probe']
    inst, dt = last['inst'], last['datatype']
    st.session_state[f"rate_{inst}"] = last['rate']
    for k, field in (("fpi_species" if inst == 'fpi' else f"dt_{inst}_{last['rate']}", 'datatype'),
                     (f"q_{inst}_{dt}", 'quantity'), (f"sp_{inst}_{dt}", 'species'),
                     (f"c_{inst}_{last['quantity']}", 'coord')):
        st.session_state[k] = last[field]
    _set_form_time(req['trange'])


def _restore_request(req: dict):
    """Put a past request back into the form and load it."""
    _fill_form(req)
    errors = _run_load(req['specs'], req['probe'], req['trange'])
    if st.session_state.get('request') != req:
        st.session_state['sidebar_error'] = "; ".join(errors)


# ============================================================================
# Mission info
# ============================================================================

@st.dialog("MMS Mission", width="large")
def view_mission_modal():
    """MMS mission details. Styles live in styles.py, diagrams in mission_svg.py."""
    from mission_svg import orbit_svg, formation_svg

    st.markdown("""
    <p class="mission-lede">
        NASA's Magnetospheric Multiscale mission studies <strong>magnetic reconnection</strong>, the process
        that converts magnetic energy into particle energy and heat. Four identical spacecraft, launched on
        13 March 2015, fly close enough to resolve the electron diffusion region at its own scale.
    </p>
    """, unsafe_allow_html=True)

    figures = [
        ("4", "", "Identical spacecraft in a tetrahedron"),
        ("7", "km", "Closest spacing flown, 2016"),
        ("30", "ms", "Electron distributions, FPI burst"),
        ("8192", "/s", "Field samples, SCM and EDP burst"),
    ]
    for col, (value, unit, label) in zip(st.columns(4), figures):
        unit_html = f'<span class="unit">{unit}</span>' if unit else ""
        col.markdown(
            f'<div class="mission-figure"><div class="value">{value}{unit_html}</div>'
            f'<div class="label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(f"""
    <div class="mission-diagrams">
        <figure class="mission-section">
            <h4>Orbit</h4>
            {orbit_svg()}
            <figcaption>Elliptical orbit at 28° inclination, perigee 1.2 R<sub>E</sub>. Phase 1 crossed the dayside
            magnetopause; phase 2 raised apogee into the magnetotail. Distances to scale.</figcaption>
        </figure>
        <figure class="mission-section">
            <h4>Formation</h4>
            {formation_svg()}
            <figcaption>The tetrahedron is resized for each science phase. Spin-stabilized at 3 rpm,
            so survey particle data come once per spin or faster.</figcaption>
        </figure>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h4>Instruments in This App</h4>
        <table class="mission-table">
            <thead><tr><th>Instrument</th><th>Measures</th><th>Survey</th><th>Burst</th></tr></thead>
            <tbody>
                <tr><td>FGM</td><td>DC magnetic field</td><td>8 to 16 /s</td><td>128 /s</td></tr>
                <tr><td>SCM</td><td>AC magnetic field, waves</td><td>32 /s</td><td>8192 /s</td></tr>
                <tr><td>FSM</td><td>FGM and SCM merged, DC to kHz (L3)</td><td></td><td>8192 /s</td></tr>
                <tr><td>EDP</td><td>Electric field, spacecraft potential</td><td>32 /s</td><td>8192 /s</td></tr>
                <tr><td>EDI</td><td>Electric field and E×B drift from electron beams</td><td>sparse</td><td>sparse</td></tr>
                <tr><td>FPI</td><td>Ion and electron moments and spectra, 10 eV to 30 keV</td><td>4.5 s</td><td>150 / 30 ms</td></tr>
                <tr><td>HPCA</td><td>Ion composition H⁺, He⁺, He⁺⁺, O⁺, 1 eV to 40 keV</td><td>10 s</td><td>10 s</td></tr>
                <tr><td>FEEPS</td><td>Energetic electrons and ions, tens to hundreds of keV</td><td>2.5 s</td><td>0.3 s</td></tr>
                <tr><td>EIS</td><td>Energetic ion composition by time of flight</td><td>2.5 s</td><td>0.6 s</td></tr>
                <tr><td>MEC</td><td>Position, velocity, field-model coordinates</td><td>30 s</td><td></td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h4>Science Objectives</h4>
        <ul class="grid-2">
            <li><strong>Reconnection physics</strong> What starts and stops it, and how field lines break and reconnect</li>
            <li><strong>Particle acceleration</strong> How particles are heated and accelerated to high energies</li>
            <li><strong>Turbulence</strong> The role of turbulence in reconnection, and reconnection inside turbulence</li>
            <li><strong>Diffusion region</strong> The structure of the electron diffusion region (EDR)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Each entry is a peer-reviewed MMS result; links resolve via DOI.
    st.markdown("""
    <div class="mission-section" style="margin-top:16px">
        <h4>Selected MMS Results</h4>
        <ul class="grid-2">
            <li><strong>Electron-only reconnection</strong> Reconnection in the turbulent magnetosheath without ion coupling, with super-Alfvénic electron jets.
                <a href="https://doi.org/10.1038/s41586-018-0091-5" target="_blank">Phan et al. 2018, Nature</a></li>
            <li><strong>Turbulence-driven reconnection</strong> 256 reconnection events in 60 magnetosheath turbulence intervals; electron-only events dominate when the correlation length is ≲ 20 d<sub>i</sub>.
                <a href="https://doi.org/10.1063/5.0071106" target="_blank">Stawarz et al. 2022, Phys. Plasmas</a></li>
            <li><strong>Cold ions at the magnetopause</strong> Cold ions of ionospheric origin reduce the Hall current and Hall electric field in magnetopause reconnection.
                <a href="https://doi.org/10.1029/2018GL079051" target="_blank">Toledo-Redondo et al. 2018, GRL</a></li>
            <li><strong>Anomalous electric field in the EDR</strong> In 13 magnetotail EDRs, electromagnetic anomalous viscosity supplies up to ~20% of the reconnection electric field, typically under 5%.
                <a href="https://doi.org/10.1038/s41467-025-65535-z" target="_blank">Zhong et al. 2025, Nat. Commun.</a></li>
            <li><strong>Machine-learning EDR search</strong> A neural network trained on 32 known dayside EDRs found 18 new candidates in phase 1a data.
                <a href="https://doi.org/10.1029/2020EA001530" target="_blank">Lenouvel et al. 2021, Earth Space Sci.</a></li>
            <li><strong>Flux ropes in the magnetotail</strong> Automated survey of 2017 to 2022: 181 ion-scale flux ropes and 263 magnetic loops, sized near the ion gyroradius.
                <a href="https://doi.org/10.1029/2023JA032231" target="_blank">Smith et al. 2024, JGR</a></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Close", width="stretch"):
        st.rerun()


# ============================================================================
# Data form
# ============================================================================

APP_LEDE = (
    "Load field and particle data from NASA's Magnetospheric Multiscale (MMS) mission on one or all four "
    "spacecraft and study them in one place: event overviews, the upstream solar wind and the region of the "
    "interval, plasma parameters, power and wavelet spectra with spectral ranges classified by plasma scale, PDFs, "
    "turbulence intensity, structure functions, scale-dependent kurtosis, phase coherence, the energy cascade rate and "
    "PVI. Any plots can be put one under another. The data come from the MMS Science Data "
    "Center and NASA CDAWeb."
)

# Published events with burst data, as starting points
EXAMPLE_EVENTS = [
    ("Dayside magnetopause electron diffusion region (Burch et al. 2016)", "2015-10-16 13:05:30", "2015-10-16 13:08:00"),
    ("Magnetotail electron diffusion region (Torbert et al. 2018)", "2017-07-11 22:33:30", "2017-07-11 22:34:30"),
]


def _use_example():
    """Fill in the time range of a published event; the chosen products and data rate stay as they are."""
    choice = st.session_state.get("example_event")
    for name, t0, t1 in EXAMPLE_EVENTS:
        if name == choice:
            _set_form_time((t0, t1))
    st.session_state["example_event"] = None


def _sync_end_date():
    """A window within one day moves with its start date. A longer one keeps the end date the
    user chose, unless that would fall before the start."""
    start, end = st.session_state["start_date"], st.session_state["end_date"]
    if end < start or end == st.session_state.get("_last_start_date"):
        st.session_state["end_date"] = start


def _time_range_inputs(prefix: str = ""):
    """Start and end date and time; returns (start, end) datetimes. The defaults are set by the caller."""
    from datetime import datetime
    S, today = st.session_state, date.today()
    t1, t2, t3, t4 = st.columns(4)
    t1.date_input("Start Date", key=f"{prefix}start_date", min_value=MISSION_START, max_value=today,
                  format="YYYY-MM-DD", on_change=_sync_end_date if not prefix else None)
    t2.time_input("Start Time (UTC)", key=f"{prefix}start_time", step=60)
    t3.date_input("End Date", key=f"{prefix}end_date", min_value=MISSION_START, max_value=today, format="YYYY-MM-DD")
    t4.time_input("End Time (UTC)", key=f"{prefix}end_time", step=60)
    if not prefix:
        S["_last_start_date"] = S["start_date"]
    return (datetime.combine(S[f"{prefix}start_date"], S[f"{prefix}start_time"]),
            datetime.combine(S[f"{prefix}end_date"], S[f"{prefix}end_time"]))


def _newest(latest: str | None) -> date:
    """The newest day with public data, or 40 days ago when it is not known."""
    from datetime import timedelta
    try:
        return date.fromisoformat(latest)
    except (TypeError, ValueError):
        return date.today() - timedelta(days=40)


def _step(number: int, title: str):
    st.markdown(f"<div class='form-step'><span class='form-step-n'>{number}</span>{title}</div>",
                unsafe_allow_html=True)


def _quiet(fn, *args):
    """The answer of the SDC, or None when it cannot be asked."""
    try:
        return fn(*args)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=3600)
def _latest_public_date(spec: dict):
    """Newest public file date of a product (asked hourly)."""
    from downloader import sdc_latest_date
    return _quiet(sdc_latest_date, spec)


@st.cache_data(show_spinner=False, ttl=600)
def _files_in_window(spec: dict, start, end):
    from downloader import sdc_files
    return _quiet(sdc_files, spec, start, end)


@st.cache_data(show_spinner=False, ttl=120)
def _estimate(specs: list, probe_choice: str, start, end):
    """What a load downloads: see downloader.download_estimate, and the number of subsets cut by CDAWeb."""
    from downloader import download_estimate
    sdc = [s for sp in specs for p in _probes(probe_choice) for s in _spec_sdc(sp, p)]
    est = _quiet(download_estimate, [s for s in sdc if not s['subset']], start, end)
    return est and est | {'subsets': sum(s['subset'] for s in sdc)}


def _fmt_bytes(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


def _fmt_eta(s: float) -> str:
    """Expected time as a range: downloads from the SDC vary by about ±30 % from hour to hour."""
    lo, hi = 0.8 * s, 1.4 * s
    if hi < 20:
        return "under 20 s"
    a, b = _fmt_seconds(lo), _fmt_seconds(hi)
    if a == b:
        return f"about {a}"
    if a.split()[-1] == b.split()[-1]:
        a = a.rsplit(" ", 1)[0]
    return f"{a} to {b}"


def _fmt_seconds(s: float) -> str:
    if s < 60:
        return f"{max(5, int(round(s / 5) * 5))} s"
    if s < 3600:
        return f"{int(round(s / 60))} min"
    return f"{s / 3600:.1f} h"


@st.cache_data(show_spinner=False, ttl=1800)
def _day_events(day: str):
    """SDC events touching this UTC day (burst segments, survey regions, mode changes)."""
    from datetime import datetime, timedelta
    from downloader import sdc_events
    d0 = datetime.strptime(day, "%Y-%m-%d")
    ev = _quiet(sdc_events, d0 - timedelta(days=1), d0 + timedelta(days=1))
    return None if ev is None else ev[(ev['end'] >= d0) & (ev['start'] < d0 + timedelta(days=1))].reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=1800)
def _day_files(spec: dict, day: str):
    from downloader import sdc_day_files
    return _quiet(sdc_day_files, spec, day)


def _pick_burst_interval():
    """Table row picked: put that burst interval into the time range and switch to burst."""
    from datetime import timedelta
    sel = st.session_state.get("burst_table")
    rows = sel.selection.rows if sel else []
    table = st.session_state.get("_burst_rows")
    if not rows or table is None:
        return
    row = table.iloc[rows[0]]
    t0 = row['start'].to_pydatetime().replace(second=0, microsecond=0)
    t1 = row['end'].to_pydatetime()
    if t1.second or t1.microsecond:
        t1 = t1.replace(second=0, microsecond=0) + timedelta(minutes=1)
    st.session_state["start_date"], st.session_state["start_time"] = t0.date(), t0.time()
    st.session_state["end_date"], st.session_state["end_time"] = t1.date(), t1.time()
    inst_key = st.session_state.get("inst_key")
    if inst_key in INSTRUMENTS and 'brst' in INSTRUMENTS[inst_key].rates:
        st.session_state[f"rate_{inst_key}"] = 'brst'


_RATE_COLORS = {'brst': '#2ca02c', 'fast': '#1f77b4', 'srvy': '#1f77b4', 'slow': '#9a9a9a'}


def _render_availability(start, end, probe: str, inst_key: str, rate: str, datatype: str):
    """What exists on the start date for this instrument: its files at every data rate,
    the burst intervals with their SITL comments, and the survey modes."""
    import pandas as pd
    import plotly.graph_objects as go
    from downloader import burst_intervals
    from plots import FONT, PLOTLY_CONFIG
    inst = INSTRUMENTS[inst_key]
    day = start.strftime("%Y-%m-%d")
    day0 = pd.Timestamp(day)
    day1 = day0 + pd.Timedelta(days=1)
    box = st.expander(f"{inst.short} Data Availability on {day}", expanded=rate == 'brst', key=f"avail_{inst_key}_{rate}",
                      on_change="rerun")
    if not box.open:
        return            # nothing is asked from the SDC
    with box:
        ev = _day_events(day)
        bursts = burst_intervals(ev) if ev is not None and not ev.empty else pd.DataFrame(
            columns=['start', 'end', 'segments', 'comment'])
        sc = f"mms{probe}"
        lanes = []
        for r in inst.rates:
            dts = inst.rates[r]
            d = datatype if datatype in dts else dts[0]
            files = _day_files(dict(probe=probe, instrument=inst.sdc_id or inst.key, rate=r, level=inst.level, descriptor=d), day)
            if not files:
                continue
            starts = pd.to_datetime([f[0] for f in files])
            nxt = list(starts[1:]) + [day1]
            ends = []
            for s0, s1 in zip(starts, nxt):
                if r == 'brst':
                    cover = bursts[(bursts['start'] <= s0 + pd.Timedelta(seconds=30)) & (bursts['end'] > s0)]
                    e = cover['end'].max() if len(cover) else s0 + pd.Timedelta(minutes=2)
                    ends.append(min(e, s1))
                else:
                    ends.append(min(s1, day1))
            label = f"{inst.short} {RATE_LABELS.get(r, r.upper())}" + (f" {d.upper()}" if len(dts) > 1 and inst_key != 'fpi' else "")
            lanes.append((label, pd.DataFrame({
                'start': starts, 'end': ends,
                'description': [f"file {_fmt_bytes(f[1])}" for f in files]}), _RATE_COLORS.get(r, '#1f77b4')))
        if ev is not None and 'brst' in inst.rates and not bursts.empty:
            lanes.append(("Burst (SITL)", bursts.rename(columns={'comment': 'description'}), '#2ca02c'))
        if ev is not None and inst_key != 'mec':
            lanes.append(("Fast survey", ev[(ev['type'] == 'SROI') & (ev['sc'] == sc)], '#1f77b4'))
        if ev is not None and inst_key == 'fpi':
            lanes.append(("FPI slow", ev[(ev['type'] == 'mode_change') & (ev['sc'] == sc)], '#9a9a9a'))
        lanes = [l for l in lanes if not l[1].empty]
        if not lanes:
            st.caption(f"No {inst.short} files or events found for {_craft(probe)} on this day.")
            return
        fig = go.Figure()
        for name, rows, color in lanes:
            s0 = rows['start'].clip(lower=day0)
            s1 = rows['end'].clip(upper=day1)
            dur_ms = (s1 - s0).dt.total_seconds().clip(lower=20) * 1000
            fig.add_trace(go.Bar(
                y=[name] * len(rows), x=dur_ms, base=s0, orientation='h', marker_color=color,
                name=name, showlegend=False, width=0.6,
                customdata=list(zip(rows['start'].dt.strftime('%H:%M:%S'), rows['end'].dt.strftime('%H:%M:%S'),
                                    rows['description'].fillna(''))),
                hovertemplate="%{customdata[0]} – %{customdata[1]}<br>%{customdata[2]}<extra>" + name + "</extra>",
            ))
        fig.add_vrect(x0=start, x1=end, fillcolor='rgba(70,100,220,0.12)', line_width=0)
        fig.update_layout(
            height=60 + 34 * len(lanes), margin=dict(l=150, r=20, t=10, b=30), barmode='overlay',
            plot_bgcolor='white', paper_bgcolor='white', font=FONT,
            xaxis=dict(type='date', range=[day0, day1], showline=True, linecolor='black', mirror=True,
                       tickfont=dict(color='black'), showgrid=True, gridcolor='#E5E5E5'),
            yaxis=dict(categoryorder='array', categoryarray=[l[0] for l in lanes][::-1],
                       showline=True, linecolor='black', mirror=True, tickfont=dict(color='black')),
        )
        st.plotly_chart(fig, width="stretch", config={**PLOTLY_CONFIG, 'displayModeBar': False})
        st.caption(f"Shaded: the chosen window. File bars are {_craft(probe)} {inst.short} files (hover for size); "
                   "burst intervals are taken on all four spacecraft at once.")
        if 'brst' not in inst.rates:
            return
        if bursts.empty:
            st.caption("No burst data were selected on this day." if ev is not None else
                       "The list of burst intervals could not be read from the SDC just now.")
            return
        table = pd.DataFrame({
            'Start': bursts['start'].dt.strftime('%H:%M:%S'),
            'End': bursts['end'].dt.strftime('%H:%M:%S'),
            'Length': [_duration_text(a, b) for a, b in zip(bursts['start'], bursts['end'])],
            'Segments': bursts['segments'],
            'Scientist-in-the-Loop Comment': bursts['comment'],
        })
        st.session_state["_burst_rows"] = bursts
        st.dataframe(table, hide_index=True, width="stretch", key="burst_table",
                     on_select=_pick_burst_interval, selection_mode="single-row",
                     height=min(36 * (len(table) + 1) + 4, 320))
        st.caption("Pick a row to fill in that interval and set the data rate to burst")


def render_nasa_download_form():
    """Three steps: instrument, product, time range. Options come from catalog.py."""
    # --- 1. Instrument -------------------------------------------------------
    _step(1, "Instrument and Spacecraft")
    c_inst, c_probe = st.columns([3, 1])
    inst_key = c_inst.selectbox("Instrument", list(INSTRUMENTS), key="inst_key", format_func=lambda k: INSTRUMENTS[k].name)
    inst = INSTRUMENTS[inst_key]
    probe = c_probe.selectbox("Spacecraft", ["1", "2", "3", "4", "all"], key="probe",
                              format_func=lambda p: "All Four" if p == "all" else _craft(p),
                              help="The four spacecraft fly in a tetrahedron, typically 10 to 160 km apart. "
                                   "All Four loads the same product on each, for overlays and formation shape.")
    probes = _probes(probe)
    ref_probe = probes[0]
    st.caption(inst.desc)

    # --- 2. Product ----------------------------------------------------------
    _step(2, "Data Product")
    several = lambda options: any(len(v) > 1 for v in options.values())
    n_boxes = 1 + (inst_key == 'fpi' or several(inst.rates)) + several(inst.quantities) + several(inst.species) + several(inst.coords)
    cols = iter(st.columns(max(n_boxes, 3)))

    def choose(label: str, options: list, key: str, name=str, help: str = None):
        """The only option, or a box when there are several."""
        if len(options) < 2:
            return options[0] if options else ''
        return next(cols).selectbox(label, options, key=key, format_func=name, help=help or None)
    rate = next(cols).selectbox("Data Rate", list(inst.rates), key=f"rate_{inst_key}",
                                format_func=lambda r: RATE_LABELS.get(r, r.upper()), help=inst.rate_help or None)
    if inst_key == 'fpi':
        names = {'': 'Ions and electrons', 'dis-moms': 'Ions (DIS)', 'des-moms': 'Electrons (DES)'}
        datatype = choose("Species", [''] + inst.rates[rate], "fpi_species", names.get, inst.datatype_help)
    else:
        datatype = choose("Datatype", inst.rates[rate], f"dt_{inst_key}_{rate}", str.upper, inst.datatype_help)
    quantity = choose("Quantity", quantities_for(inst, datatype or 'dis-moms'), f"q_{inst_key}_{datatype}")
    species = choose("Species", inst.species.get(datatype, []), f"sp_{inst_key}_{datatype}", lambda x: SPECIES_LABELS.get(x, x))
    coord = choose("Coordinates", coords_for(inst, quantity), f"c_{inst_key}_{quantity}", str.upper,
                   "GSE: X to the Sun, Z to ecliptic north. GSM: X to the Sun, Z along the dipole. DSL/DBCS: spacecraft "
                   "spin frames. LMN: minimum variance frame computed from this interval, separately for each spacecraft.")

    descriptor = datatype or ('dis-moms' if inst_key == 'fpi' else None)
    sdc_id = inst.sdc_id or inst.key
    level = inst.level
    file_stem = "_".join(p for p in (f"mms{'*' if probe == 'all' else probe}", sdc_id, rate, level,
                                     descriptor or "") if p)
    product = dict(probe=ref_probe, instrument=sdc_id, rate=rate, level=level, descriptor=descriptor)
    latest = _latest_public_date(product)
    st.caption(
        f"Files `{file_stem}`, level {level.upper()} (the public science level)"
        + (f", newest public file {latest}" if latest else "")
    )

    spec = dict(inst=inst_key, rate=rate, datatype=datatype or '', quantity=quantity,
                species=species, coord=coord)
    extras = st.session_state.setdefault("extra_products", [])
    if extras:
        st.markdown("<div class='form-note' style='text-align:left'>Load List</div>", unsafe_allow_html=True)
        for i, s_ in enumerate(extras):
            c_lbl, c_rm = st.columns([5, 1], vertical_alignment="center")
            c_lbl.markdown(f"<div class='load-item'>{_spec_label(s_)}</div>", unsafe_allow_html=True)
            c_rm.button("Remove", key=f"rm_extra_{i}", on_click=_remove_spec, args=(i,), type="tertiary")
    in_list = spec in extras
    st.button("Already in the Load List" if in_list else "Add to the Load List",
              on_click=_add_spec, args=(spec,), disabled=in_list,
              help="Load several products for one interval. They are drawn as stacked panels on a shared time axis.")

    # --- 3. Time range -------------------------------------------------------
    _step(3, "Time Range")
    st.selectbox("Known Events", [e[0] for e in EXAMPLE_EVENTS], index=None, key="example_event",
                 placeholder="Start from a published event (optional)", on_change=_use_example,
                 label_visibility="collapsed")
    st.caption("A known event fills in the dates and times only. Burst data exist for both events: set Data Rate "
               "to BRST above to use them.")
    if "start_date" not in st.session_state:
        from datetime import time as dtime
        st.session_state["start_date"] = st.session_state["end_date"] = _newest(latest)
        st.session_state["start_time"], st.session_state["end_time"] = dtime(12, 0), dtime(12, 30)
    start, end = _time_range_inputs()
    specs = extras + ([spec] if spec not in extras else [])
    plural = lambda n, word: f"{n} {word}{'s' if n != 1 else ''}"
    if end <= start:
        st.error("The end must be after the start")
    else:
        notes, warning = [f"Duration {_duration_text(start, end)}"], ""
        if latest and f"{start:%Y-%m-%d}" > latest:
            notes.append(f"no public {inst.short} {rate.upper()} data after {latest} yet")
        elif (files := _files_in_window(product, start, end)) == []:
            notes.append("no files cover this window")
        elif files and rate == 'brst':
            times = ", ".join(t[11:16] for *_, t in files[:6]) + (" …" if len(files) > 6 else "")
            notes.append(f"{plural(len(files), 'burst segment')} in this window, starting {times}")
        est = _estimate(specs, probe, start, end) or {'files': 0, 'subsets': 0}
        if est['subsets'] and len(notes) == 1:       # nothing said that there are no data
            notes.append(f"{plural(est['subsets'], 'subset')} cut out by CDAWeb, usually a few seconds each")
        if est['files']:
            size = f"{plural(est['files'], 'file')}, {_fmt_bytes(est['total'])}"
            if not est['missing']:
                notes.append(f"{size}, all in the local cache")
            elif est['seconds'] <= 40:
                notes.append(f"{size} to download, {_fmt_eta(est['seconds'])}")
            else:
                warning = (f"Long first load: {size}, of which {_fmt_bytes(est['missing'])} must be downloaded. Expect "
                           f"{_fmt_eta(est['seconds'])}. Repeat loads read the local cache and take seconds. A shorter "
                           "window, survey rate or one spacecraft is faster.")
        st.caption(", ".join(notes))
        if warning:
            st.warning(warning)
    _render_availability(start, end, ref_probe, inst_key, rate, datatype or 'dis-moms')

    label = f"Load {len(specs)} Products" if len(specs) > 1 else f"Load {inst.short} Data"
    if st.button(label + (" on All Four Spacecraft" if probe == "all" else ""), type="primary", width="stretch", disabled=end <= start):
        trange = [start.strftime(_FMT), end.strftime(_FMT)]
        with st.spinner(f"Downloading {plural(len(specs) * len(probes), 'dataset')}"):
            errors = _run_load(specs, probe, trange)
        if st.session_state.get('request') == {'specs': specs, 'probe': probe, 'trange': trange}:
            _go('ts')
        else:
            st.error("Download failed. " + "; ".join(errors))
            if rate == 'brst':
                st.caption("Burst data exist only for selected intervals. The burst intervals for this "
                           "day are listed under the time range.")
    st.markdown("<div class='form-note'>Data stay in this session until you export them</div>",
                unsafe_allow_html=True)


def render_orbit_form():
    """Orbit projections of the spacecraft from the MEC ephemeris."""
    import plotly.graph_objects as go
    from datetime import time as dtime, timedelta
    from downloader import load_products
    from physics import shue_magnetopause, fairfield_bow_shock
    from plots import PROBE_COLORS, auto_legend, lab_style
    S = st.session_state
    _step(1, "Projection")
    c1, c2, c3 = st.columns([1, 1, 2])
    plane = c1.selectbox("Projection Plane", ['XY', 'XZ', 'YZ'], key="orb_plane")
    coord = c2.selectbox("Coordinates", ['GSE', 'GSM', 'SM', 'GEO'], key="orb_coord")
    S.setdefault("orb_probes", ["1", "2", "3", "4"])
    probes = c3.multiselect("Spacecraft", ["1", "2", "3", "4"], key="orb_probes", format_func=_craft)
    _step(2, "Time Range")
    latest = _latest_public_date(dict(probe='1', instrument='mec', rate='srvy', level='l2', descriptor='epht89q'))
    last = _newest(latest)
    for k, v in (("orb_start_date", last - timedelta(days=3)), ("orb_start_time", dtime(0, 0)),
                 ("orb_end_date", last), ("orb_end_time", dtime(0, 0))):
        S.setdefault(k, v)
    start, end = _time_range_inputs("orb_")
    days = (end - start).total_seconds() / 86400
    st.caption("One orbit takes about one day in the first mission phase and about three days since 2017. Up to 31 days."
               + (f" Ephemeris (MEC) available to {latest}." if latest else ""))
    if days <= 0:
        st.error("The end must be after the start")
    elif days > 31:
        st.warning(f"The interval is {days:.0f} days long. Choose at most 31 days.")
    if not probes:
        st.caption("Pick at least one spacecraft")
    if st.button("Plot Orbits", type="primary", width="stretch", disabled=not (0 < days <= 31) or not probes):
        S["orb_request"] = (tuple(sorted(probes)), (start.strftime(_FMT), end.strftime(_FMT)), coord.lower())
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
            with st.spinner(f"Loading the ephemeris of {_craft(p)}"):
                df = load_products(resolve('mec', p, 'srvy', 'epht89q', 'Position', '', crd), list(trange))['MEC']
        except Exception as e:
            errors.append(f"{_craft(p)}: {e}")
            continue
        step = max(1, len(df) // 5000)
        xyz = df[['X', 'Y', 'Z']].to_numpy()[::step] / R_E
        span = max(span, float(np.nanmax(np.abs(xyz[:, [h, v]]))) + 3)
        fig.add_trace(go.Scatter(x=xyz[:, h], y=xyz[:, v], mode='lines', name=_craft(p),
                                 line=dict(color=PROBE_COLORS[p], width=1.8), customdata=df.index[::step].strftime('%Y-%m-%d %H:%M'),
                                 hovertemplate="%{customdata}<br>%{x:.1f}, %{y:.1f} R<sub>E</sub><extra>" + _craft(p)
                                               + "</extra>"))
        fig.add_trace(go.Scatter(x=[xyz[-1, h]], y=[xyz[-1, v]], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=PROBE_COLORS[p], size=8)))
    for e in errors:
        st.warning(f"Not loaded: {e}")
    if len(errors) == len(probes_):
        return
    if earth := _earth_image():
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2, xanchor='center',
                             yanchor='middle', sizing='stretch', layer='above')
    lab_style(fig, height=640, xtitle=f"{plane[0]} {crd.upper()} [R<sub>E</sub>]",
              ytitle=f"{plane[1]} {crd.upper()} [R<sub>E</sub>]", title=f"MMS orbits | {_when(trange)}")
    fig.update_xaxes(range=[span, -span] if h == 0 else [-span, span], scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-span, span], constrain='domain')
    fig.update_layout(width=700)
    _show(auto_legend(fig, width=700), "orbits", scope=f"{plane}/{crd}")
    st.caption("MEC positions. Dots mark the end of each track; the four spacecraft are so close together that their "
               "tracks coincide." + (" X points to the Sun, which is on the left." if h == 0 and crd in ('gse', 'gsm') else "")
               + (" Boundaries: Shue et al. (1998) magnetopause and Fairfield (1971) bow shock for average solar wind "
                  "(P_dyn 2 nPa, B_z 0)." if plane != 'YZ' and crd in ('gse', 'gsm') else ""))


@st.cache_data(show_spinner=False, ttl=3600, max_entries=2)
def _read_upload(raw: bytes) -> dict:
    from downloader import read_cdf
    return read_cdf(raw)


def render_upload_form():
    """Upload a CDF file: its scalar and vector variables become datasets."""
    _step(1, "Upload a CDF File")
    up = st.file_uploader("CDF File", type=['cdf'], label_visibility="collapsed",
                          help="A CDF file from MMS or another space physics mission.")
    if up is None:
        st.caption("Variables with one value or a 3-component vector per time are read, each on its own time axis. "
                   "Plasma parameters, the cascade rate, the overview and the solar wind need data loaded from the SDC.")
        return
    try:
        with st.spinner("Reading the file"):
            found = _read_upload(up.getvalue())
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        return
    _step(2, "Variables")
    kind = {n: df.attrs.get('kind', '') for n, df in found.items()}
    first = [n for n in found if kind[n] == 'vector'] or list(found)
    picked = st.multiselect("Variables", list(found), default=first[:3], key=f"up_vars_{up.file_id}",
                            format_func=lambda n: f"{n} ({kind[n]}, {len(found[n]):,} samples)")
    st.caption(f"{len(found)} time series in {up.name}")
    if st.button("Open the Variables", type="primary", width="stretch", disabled=not picked):
        S = st.session_state
        S.data = {n: found[n] for n in picked}
        S.data_loaded, S.subsample_cache, S.load_warnings = True, {}, []
        S.download_info = {'contexts': [], 'file': up.name}
        S.request = {'specs': [], 'file': up.name}
        _forget_page_settings()
        _go('ts')


@st.cache_resource(show_spinner=False)
def _last_updated() -> str:
    """Date of the deployed build: the last commit, else the newest source file."""
    import os
    import subprocess
    from datetime import datetime
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(['git', 'log', '-1', '--format=%cI'], cwd=here, capture_output=True,
                             text=True, timeout=5).stdout.strip()
        when = datetime.fromisoformat(out)
    except Exception:
        when = datetime.fromtimestamp(max(os.path.getmtime(os.path.join(here, f))
                                          for f in os.listdir(here) if f.endswith('.py')))
    return when.strftime('%B %d, %Y')


def render_data_loader():
    st.markdown(f"## {APP_NAME}")
    st.markdown(f"<p class='lede'>{APP_LEDE}</p>", unsafe_allow_html=True)

    req = st.session_state.get('request')
    if st.session_state.get('data_loaded') and req:
        loaded = ", ".join(x for x in _request_summary(req, st.session_state.download_info.get('loaded')) if x)
        c1, c2 = st.columns([5, 2], vertical_alignment="center")
        c1.markdown(f"<div class='loaded-banner'><span>Loaded</span> {loaded}</div>", unsafe_allow_html=True)
        if c2.button("Back to Analysis", width="stretch"):
            _go('ts')

    mode = st.segmented_control(
        "Start With", ["Load MMS Data", "Plot Orbits", "Upload CDF File"],
        default="Load MMS Data", key="start_mode", label_visibility="collapsed",
    ) or "Load MMS Data"
    if mode == "Load MMS Data":
        render_nasa_download_form()
    elif mode == "Plot Orbits":
        render_orbit_form()
    else:
        render_upload_form()

    st.markdown(
        f"""
        <div class="ack">
            This work relies on the efforts of the whole MMS team, including instrument development,
            science operations and the Science Data Center at the University of Colorado.
            <a href="https://doi.org/10.1007/s11214-015-0164-9" target="_blank">Burch et al. 2016, Space Sci. Rev.</a>
            <p class="author">Built by <a href="https://dwojcik1.github.io" target="_blank">Dariusz A. Wójcik</a>,
            Last updated: {_last_updated()}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_citation()


APP_URL = "https://mms-turbulence-lab.streamlit.app"
SOURCE_URL = "https://github.com/dwojcik1/mms-turbulence-lab"
APP_DOI = ""        # the DOI of all versions from Zenodo, once there is one, for example 10.5281/zenodo.1234567


def _render_citation():
    """How to cite the app, folded at the bottom of the first page."""
    year = _last_updated()[-4:]
    link = f"https://doi.org/{APP_DOI}" if APP_DOI else APP_URL
    field = f"  doi     = {{{APP_DOI}}},\n" if APP_DOI else ""
    _, middle, _ = st.columns([1, 4, 1])
    with middle.expander("How to Cite This App", icon=":material/format_quote:", type="compact", key="quiet_cite"):
        st.caption("Reference")
        st.code(f"Wójcik, D. A. ({year}). {APP_NAME} [Computer software]. {link}", language=None, wrap_lines=True)
        st.caption("Sentence for the acknowledgements, methods or data availability section")
        st.code(f"Figures and analysis were made with the {APP_NAME} (Wójcik, {year}; {link}), which reads the data "
                "from the MMS Science Data Center and NASA CDAWeb.", language=None, wrap_lines=True)
        st.caption("BibTeX")
        st.code(f"@software{{wojcik_mms_turbulence_lab,\n  author  = {{W{{\\'o}}jcik, Dariusz A.}},\n"
                f"  title   = {{{APP_NAME}}},\n  year    = {{{year}}},\n{field}  url     = {{{APP_URL}}},\n"
                f"  note    = {{Source code: {SOURCE_URL}}}\n}}", language="bibtex", wrap_lines=True)
        st.caption("Please also cite the instrument papers of the data you use, "
                   "[Burch et al. (2016)](https://doi.org/10.1007/s11214-015-0164-9) for the mission, and the MMS "
                   "Science Data Center.")


# ============================================================================
# Sidebar
# ============================================================================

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
        except Exception as e:
            st.error(f"Could not collect the files: {e}")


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
            _go('load')
        data, req = S.get('data') or {}, S.get('request')
        loaded = bool(S.get('data_loaded') and data and req)
        if loaded:
            _sb_label("Loaded Data", first=True)
            if req.get('file'):
                st.markdown(f"<div class='sb-card'><b>{req['file']}</b><br>{len(data)} variable"
                            f"{'s' if len(data) != 1 else ''}</div>", unsafe_allow_html=True)
            else:
                products, sc, when = _request_summary(req, S.download_info.get('loaded'))
                reg = next((r for p, t in S.download_info['contexts'] if (r := region_label(p, t))), '')
                st.markdown(f"<div class='sb-card'><b>{products}</b><br>{sc}, "
                            f"{_duration_text(*[pd.Timestamp(t) for t in req['trange']])}<br><span class='mono'>{when}</span>"
                            + (f"<br>{reg}" if reg else "") + "</div>", unsafe_allow_html=True)
                for col, label, direction, side in zip(st.columns(2), ("← Earlier", "Later →"), (-1, 1), ("before", "after")):
                    if col.button(label, width="stretch", help=f"Same products, the window just {side} this one"):
                        with st.spinner("Loading"):
                            _shift_request(direction)
                        st.rerun()
            if missing := S.get('load_warnings'):
                st.warning("Not loaded: " + (missing[0] if len(missing) == 1 else "".join(f"\n- {m}" for m in missing)))
            if err := S.pop('sidebar_error', None):
                st.caption(f"Could not load that window: {err}")
            c1, c2 = st.columns(2)
            if c1.button("New Request", width="stretch", help="Back to the data form, filled in with this request"):
                _go('load')
            history = [h for h in S.get('history', []) if h != req]
            with c2.popover("Recent", width="stretch", disabled=not history):
                for i, h in enumerate(history):
                    if st.button(", ".join(_request_summary(h)), key=f"hist_{i}", type="tertiary"):
                        with st.spinner("Loading"):
                            _restore_request(h)
                        st.rerun()

            _sb_label("Colors")
            _render_color_choice()

        _sb_label("Tools", first=not loaded)
        c1, c2 = st.columns(2)
        if loaded:
            with c1.popover("Export", width="stretch"):
                _render_export(data)
            if _share_params():
                with c2.popover("Share Link", width="stretch"):
                    st.caption("This link reopens the same products, spacecraft, interval and page. "
                               "The address bar holds it too.")
                    st.code(_share_link(), language=None, wrap_lines=True)
            c1, c2 = st.columns(2)
        if c1.button("Mission Info", width="stretch", help="About the MMS mission"):
            view_mission_modal()
        st.checkbox("Show Timing", key="perf_telemetry", help="Show how long downloads and computations take")
        st.markdown("<div class='sidebar-author'>Built by "
                    "<a href='https://dwojcik1.github.io' target='_blank'>Dariusz A. Wójcik</a></div>",
                    unsafe_allow_html=True)


# ============================================================================
# Shared helpers for the analysis pages
# ============================================================================

_MAGNITUDES = ('bt', 'et', 'vt', 'r', 'magnitude')


def _is_magnitude(df, col) -> bool:
    return df.attrs.get('kind') == 'vector' and str(col).lower() in _MAGNITUDES


def _is_position(df) -> bool:
    return df.attrs.get('instrument') == 'MEC' and df.attrs.get('label') == 'R'


def _pick_dataset(col, keys: list, name: str) -> str:
    """Dataset of the current plot. The second plot starts with the second dataset, and so on."""
    if len(keys) == 1:
        return keys[0]
    if st.session_state.get(_k(name)) not in keys:
        st.session_state.pop(_k(name), None)
    return col.selectbox("Dataset", keys, index=_POSITION % len(keys), key=_k(name), width=200)


def _info_of(df, info: dict) -> dict:
    """Probe and interval of one dataset (none for an uploaded file)."""
    return {'probe': df.attrs.get('probe', ''), 'trange': df.attrs.get('trange'), 'file': info.get('file')}


def _pick_context(place, info: dict, name: str) -> dict:
    """{'probe', 'trange'} for pages that work on a spacecraft instead of a dataset."""
    contexts = info['contexts']
    probes = [p for p, _ in contexts]
    probe = probes[0]
    if len(probes) > 1:
        if st.session_state.get(_k(name)) not in probes:
            st.session_state.pop(_k(name), None)
        probe = place.selectbox("Spacecraft", probes, index=_POSITION % len(probes), key=_k(name), format_func=_craft,
                                width=130)
    return {'probe': probe, 'trange': list(contexts[0][1])}


def _options(place):
    """Settings that are changed less often, behind one button."""
    return place.popover("Options", icon=":material/tune:", key=f"options_{_STAGE.page}{_suffix()}")


def _head(title: str):
    """Title of a page. Returns the place for a button at the right end of its line."""
    head = st.container(horizontal=True, vertical_alignment="center", key="plot_head")
    head.markdown(f"### {title}", width="stretch")
    return head.container(width="content")


def _pick_variable(place, df, key: str, options: list, n_datasets: int) -> str:
    """Variable of the current plot: the choice of the first plot, or with a single dataset the next variable.
    Buttons for a few variables, a list for the energy channels of a spectrogram."""
    S = st.session_state
    if S.get(_k(key)) not in options:
        S[_k(key)] = options[_POSITION % len(options)] if n_datasets == 1 else \
            S[key] if S.get(key) in options else options[0]
    if len(options) == 1:
        return options[0]
    if len(options) > 7:
        return place.selectbox("Variable", options, key=_k(key), width=220)
    return place.segmented_control("Variable", options, key=_k(key), required=True,
                                   format_func=lambda c: _button_name(df, c))


def _interval_title(probe, label, coord, index) -> str:
    a, b = index[0], index[-1]
    when = (a.strftime('%d %B %Y'), f"{a:%H:%M:%S} – {b:%H:%M:%S}") if a.date() == b.date() else \
        (f"{a:%d %b %Y %H:%M} – {b:%d %b %Y %H:%M}",)
    return " | ".join(p for p in (_craft(probe), label, coord, *when) if p)


def _span(df, tr=None) -> list:
    """First and last time for a title: the requested interval where the data fill it to within 1 % or 10 s."""
    import pandas as pd
    a, b = df.index[0], df.index[-1]
    if tr := tr or df.attrs.get('trange'):
        a0, b0 = (pd.Timestamp(t) for t in tr)
        near = max(pd.Timedelta(seconds=10), (b0 - a0) / 100)
        a, b = a0 if abs(a - a0) <= near else a, b0 if abs(b - b0) <= near else b
    return [a, b]


def _psd_unit(unit: str) -> str:
    if not unit:
        return "a.u."
    return f"{unit}²/Hz" if unit.isalpha() else f"({unit})²/Hz"


def _cadence(df) -> float:
    return float(np.median(np.diff(df.index.values[:20_000]).astype('int64')) / 1e9) if len(df) > 1 else float('nan')


def _coord_of(df, col=None) -> str:
    """Coordinate system for a title: none for scalars and magnitudes."""
    return df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not (col and _is_magnitude(df, col)) else ''


def _dataset_line(key, df, info) -> str:
    """One line about a dataset: spacecraft, instrument, rate, level, cadence, samples."""
    a, dt = df.attrs, _cadence(df)
    cadence = f"{1 / dt:.4g} samples/s" if 0 < dt <= 1 else f"one sample every {dt:.3g} s"
    if a.get('instrument') == 'CDF':
        return f"{key} from {info.get('file', 'the uploaded file')}, {cadence}, {len(df):,} samples"
    return (f"{_craft(a.get('probe'))}, {a.get('instrument', '')} {_RATE_WORDS.get(a.get('rate'), '')}, level "
            f"{a.get('level', '').upper()}, {cadence}, {len(df):,} samples")


def _valid(datasets: dict) -> dict:
    import pandas as pd
    return {k: v for k, v in datasets.items() if isinstance(v, pd.DataFrame) and not v.empty}


def _lines(datasets: dict) -> dict:
    return {k: v for k, v in _valid(datasets).items() if v.attrs.get('kind') != 'spectrogram'}


def _series(datasets: dict) -> dict:
    """Time series to analyze, without positions; fields first."""
    lines = {k: v for k, v in _lines(datasets).items() if not _is_position(v)}
    return {k: lines[k] for k in sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))}


def _components(df) -> list:
    """Vector components, without the magnitude."""
    return [c for c in df.columns if not _is_magnitude(df, c)][:3] if df.attrs.get('kind') == 'vector' else []


_MATH = {'bt': '|B|', 'et': '|E|', 'vt': '|V|'}


def _col_name(col) -> str:
    return _MATH.get(str(col).lower(), str(col))


def _symbol(df, col) -> str:
    """Name of a column in a legend, with real subscripts."""
    from plots import symbol
    return symbol(col, df.attrs.get('species', ''))


def _var_label(df, col) -> str:
    a = df.attrs
    if col != "Trace":
        return _symbol(df, col)
    label = 'V<sub>E×B</sub>' if a.get('label') == 'V_ExB' else a.get('label') or 'the vector'
    return f"trace of {label}" + (f"<sub>{a['species']}</sub>" if a.get('species') else "")


def _source(key, df) -> str:
    """Instrument for a title, or the variable of an uploaded file."""
    return key if df.attrs.get('instrument') == 'CDF' else df.attrs.get('instrument', key)


def _button_name(df, col) -> str:
    """Name of a variable on a selector button, set as math: B<sub>x</sub> -> $B_{x}$."""
    if col == "Trace":
        return "Trace (sum of components)"
    if col == "Vector":
        return "Vector (all components)"
    name = _symbol(df, col)
    if '<sub>' not in name:
        return f"${name}$" if name.startswith('|') else name.replace('_', '\\_')
    name = name.replace('∥', '\\parallel').replace('⊥', '\\perp')
    name = re.sub('⁺+', lambda m: f"^{{{'+' * len(m.group())}}}", name)
    return "$" + re.sub(r'<sub>(.*?)</sub>', r'_{\1}', name) + "$"


def _variable_order(df, extra: str = '') -> list:
    """Magnitude first, then the components, then the sum over the components."""
    cols = list(df.columns)
    first = [c for c in cols if _is_magnitude(df, c)]
    return first + [c for c in cols if c not in first] + ([extra] if extra and len(_components(df)) >= 2 else [])


def _bar(name: str = "main"):
    """A row of controls that wraps on narrow screens. styles.py gives all controls in it one height."""
    return st.container(horizontal=True, gap="medium", vertical_alignment="bottom", key=f"bar_{name}{_suffix()}")


def _number(place, label: str, key: str, lo: float, hi: float, default: float, unit: str = '', width: int = 130,
            help: str = None) -> float:
    """Number box that shows its limits while it is in use. A box the user has not changed follows its default."""
    S = st.session_state
    lo, hi = float(f"{lo:.3g}"), float(f"{hi:.4g}")
    first = min(max(float(f"{default:.3g}"), lo), hi)
    if S.get(key) is not None and S[key] == S.get(f"_first_{key}"):
        S[key] = first
    S[f"_first_{key}"] = first
    _clamp_state(key, lo, hi)
    text = f"{lo:.3g} to {hi:.4g}{f' {unit}' if unit else ''}"
    box = figure_settings.with_limits(place, text, f"plain {key}", width)
    return box.number_input(f"{label} [{unit}]" if unit else label, min_value=lo, max_value=hi, value=first,
                            format="%.4g", key=key, help=help)


def _clamp_state(key: str, lo: float, hi: float):
    """Keep a value typed earlier inside the limits of the data now loaded."""
    if key in st.session_state and st.session_state[key] is not None:
        st.session_state[key] = min(max(st.session_state[key], lo), hi)


def _lag_range(place, label: str, key: str, tau, first: tuple, help: str = None) -> tuple:
    """Two boxes for a range of lags in seconds."""
    lo = _number(place, f"{label} from", _k(f"{key}_lo"), tau[0], tau[-1], first[0], "s", 150)
    hi = _number(place, "to", _k(f"{key}_hi"), tau[0], tau[-1], first[1], "s", 130, help=help)
    if lo < hi:
        return lo, hi
    st.error(f"{label}: the first lag must be below the second. All lags are used until then.")
    return float(tau[0]), float(tau[-1])


def _subsampled(key, df, subsample_pts):
    cache_key = f"{key}_{subsample_pts}_{len(df)}"
    cache = st.session_state.setdefault('subsample_cache', {})
    if cache_key not in cache:
        cache[cache_key] = _subsample_df(df, subsample_pts)
        while len(cache) > 16:
            cache.pop(next(iter(cache)))
    return cache[cache_key]


def _on_grid(df, cols):
    """Columns on a uniform time grid at the median cadence, NaN in data gaps.
    Returns (times, values (n, len(cols)), dt seconds)."""
    import pandas as pd
    t_ns = df.index.values.astype('datetime64[ns]').astype('int64')
    dt = float(np.median(np.diff(t_ns[:20_000]))) / 1e9 if len(t_ns) > 1 else 1.0
    n = int(round((t_ns[-1] - t_ns[0]) / (dt * 1e9))) + 1
    if n > 3 * len(t_ns) + 10:
        return df.index, df[cols].to_numpy(dtype=np.float64), dt
    grid = np.full((n, len(cols)), np.nan)
    slot = np.clip(np.round((t_ns - t_ns[0]) / (dt * 1e9)).astype(np.int64), 0, n - 1)
    grid[slot] = df[cols].to_numpy(dtype=np.float64)
    return pd.to_datetime(t_ns[0] + np.arange(n) * dt * 1e9), grid, dt


# ============================================================================
# Time series
# ============================================================================

def _two_lines(key: str) -> str:
    """Dataset name for an axis title; when long, what stands in parentheses goes on its own line."""
    return key.replace(' (', '<br>(', 1) if len(key) > 14 else key


def _panel_title(name: str, coord: str, unit: str) -> str:
    """Axis title; the coordinates are left out when the name of the dataset has them already."""
    coord = f" {coord}" if coord and f"{coord})" not in name else ''
    name = name.replace('V_sc', 'V<sub>sc</sub>').replace('V_ExB', 'V<sub>E×B</sub>')
    return _two_lines(name) + coord + (f"<br>[{unit}]" if unit else "")


def _stack_title(frames: list) -> str:
    who = _crafts(df.attrs.get('probe') for df in frames)
    return " | ".join(x for x in (who, _interval_title('', '', '', _span(max(frames, key=len)))) if x)


def _line_panel(key, df, subsample_pts):
    from plots import curves
    plot_df = _subsampled(key, df, subsample_pts)
    traces = [(name, plot_df.index, plot_df[c].to_numpy(), color) for name, c, color in curves(df)]
    return {'kind': 'lines', 'traces': traces, 'ytitle': _panel_title(key, _coord_of(df), df.attrs.get('unit', ''))}


def _spectrogram_panel(name, df):
    unit = df.attrs.get('energy_unit', 'keV')
    return {'kind': 'spectrogram', 'df': df, 'unit': df.attrs.get('unit', ''), 'energy_unit': unit,
            'label': df.attrs.get('label', 'Flux'), 'ytitle': f"{_two_lines(name)}<br>E [{unit}]"}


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
            panels += [_spectrogram_panel(f"{base} ({_craft(df.attrs['probe'])})", df) for _, df in members]
            continue
        # 'FGM B (burst)' and the column Bx give 'FGM Bx (burst)'
        stem, _, tag = base.partition(' (')
        stem = stem.removesuffix(f" {first.attrs.get('label', '')}")
        for col in first.columns:
            traces = []
            for k, df in members:
                if col in df:
                    sub = _subsampled(k, df, subsample_pts)
                    traces.append((_craft(df.attrs['probe']), sub.index, sub[col].to_numpy(), PROBE_COLORS[df.attrs['probe']]))
            panels.append({'kind': 'lines', 'traces': traces, 'ytitle': _panel_title(
                f"{stem} {_symbol(first, col)}{f' ({tag}' if tag else ''}", _coord_of(first, col), first.attrs.get('unit', ''))})
    return panels


def render_time_series_analysis(datasets: dict, info: dict):
    from plots import curves, plot_time_series, plot_stack, plot_spectrogram
    S = st.session_state
    _head(PAGE_TITLES['render_time_series_analysis'])
    valid = _valid(datasets)
    if not valid:
        st.info("The loaded file has no time series this app can draw.")
        return
    layout = "Separate"
    if len(valid) > 1:
        names = list(valid)
        if _k("ts_panels") in S:         # forget datasets that are no longer loaded
            S[_k("ts_panels")] = [k for k in S[_k("ts_panels")] if k in names] or names
        bar = _bar()
        chosen = bar.multiselect("Panels", names, default=names, key=_k("ts_panels"),
                                 help="Drawn one under another in the order of this list. To move a panel to the end, "
                                      "remove it and choose it again.")
        if not chosen:
            st.caption("Choose at least one panel")
            return
        valid = {k: valid[k] for k in chosen}
        several = len({df.attrs.get('probe') for df in valid.values()}) > 1
        layouts = (["Spacecraft Overlay"] if several else []) + ["One Figure", "Separate"]
        if S.get(_k("ts_layout")) not in layouts:
            S[_k("ts_layout")] = layouts[0]
        layout = bar.segmented_control("Layout", layouts, key=_k("ts_layout"), required=True)
    if layout != "Separate":
        budget = max(2000, DRAWN_POINTS // len(valid))
        overlay = layout == "Spacecraft Overlay"
        panels = _overlay_panels(valid, budget) if overlay else \
            [_spectrogram_panel(k, df) if df.attrs.get('kind') == 'spectrogram' else _line_panel(k, df, budget)
             for k, df in valid.items()]
        fig = plot_stack(panels, title=_stack_title(list(valid.values())), panel_height=300 if len(panels) == 1 else 170)
        _show(fig, "spacecraft" if overlay else "stack", scope='/'.join(valid))
        st.caption("All panels share the time axis: zoom one and the others follow. "
                   "Click a legend item to show or hide it; double-click to reset.")
        _notes("  \n".join(f"{k}: {_dataset_line(k, df, info)}" for k, df in valid.items()), "About These Data")
        if overlay:
            _render_formation(tuple(info['trange']))
        return
    for key, df in valid.items():
        probe = df.attrs.get('probe')
        if df.attrs.get('kind') == 'spectrogram':
            _show(plot_spectrogram(df, _interval_title(probe, key, '', _span(df))), f"spec_{key}")
            st.caption(f"{_dataset_line(key, df, info)}, {df.shape[1]} energy channels. Color is log₁₀ "
                       f"{df.attrs.get('label', 'flux').lower()} [{df.attrs.get('unit', '')}]{_SPECTRUM_NOTES.get(key.split()[0], '')}. "
                       "The PSD page treats each channel as a variable.")
            continue
        plot_df = _subsampled(key, df, DRAWN_POINTS)
        ytitle = _panel_title(key, _coord_of(df), df.attrs.get('unit', ''))
        _show(plot_time_series(plot_df, curves(df), ytitle, _interval_title(probe, key, _coord_of(df), _span(df))), f"ts_{key}")
        st.caption(f"{_dataset_line(key, df, info)}{f', {_coord_of(df)}' if _coord_of(df) else ''}, {len(plot_df):,} points drawn")


_OMNIDIRECTIONAL = ", omnidirectional: the mean over the working telescopes"
_SPECTRUM_NOTES = {'FEEPS': _OMNIDIRECTIONAL + ", without sunlit sectors, the integral channel and a flat-field correction",
                   'EIS': _OMNIDIRECTIONAL, 'HPCA': ", the mean over the 16 polar anodes"}


@st.cache_data(show_spinner=False, ttl=3600)
def _formation(trange: tuple):
    """Shape of the tetrahedron over the interval, and its center in R_E, from MEC positions."""
    import pandas as pd
    from downloader import in_parallel, load_product
    from physics import tetrahedron_geometry
    wide = [(pd.Timestamp(t) + pd.Timedelta(minutes=m)).strftime(_FMT) for t, m in zip(trange, (-1, 1))]   # one position in 30 s
    pos = in_parallel(lambda p: load_product(resolve('mec', p, 'srvy', 'epht89q', 'Position', '', 'gse')[0], wide), "1234")
    idx = pos[0].index
    arr = np.stack([df[['X', 'Y', 'Z']].reindex(idx, method='nearest', tolerance=pd.Timedelta(seconds=45)).to_numpy()
                    for df in pos], axis=1)
    ok = np.all(np.isfinite(arr), axis=(1, 2))
    if not ok.any():
        raise ValueError("no common MEC times")
    return pd.DataFrame(tetrahedron_geometry(arr[ok]), index=idx[ok]), arr[ok].mean(axis=(0, 1)) / R_E


def _render_formation(trange: tuple):
    st.markdown("#### Formation")
    try:
        with st.spinner("Loading the positions of the four spacecraft"):
            geo, center = _formation(trange)
    except Exception as e:
        st.caption(f"The shape of the formation is not available for this interval ({e})")
        return
    med = geo.median()
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(_table_html([
        ("Mean separation", f"{med['mean_sep']:.1f} km"),
        ("Shortest, longest pair", f"{geo['min_sep'].min():.0f}, {geo['max_sep'].max():.0f} km"),
        ("Quality factor Q", f"{med['q_rr']:.2f}"),
        ("Elongation E, planarity P", f"{med['elongation']:.2f}, {med['planarity']:.2f}"),
        ("Center GSE", f"{', '.join(f'{x:.1f}' for x in center)} R<sub>E</sub>")]), unsafe_allow_html=True)
    c2.caption("Medians over the interval from MEC positions (30 s). Q = (V / V_regular)^(1/3) compares the tetrahedron "
               "with a regular one of the same mean edge: 1 is regular, and below about 0.6 curlometer and gradient "
               "estimates degrade. E = 1 − b/a and P = 1 − c/b come from the semi-axes a ≥ b ≥ c of the volumetric tensor "
               "(Robert et al. 1998); both are 0 for a regular tetrahedron.")


# ============================================================================
# Data quality and statistics
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _vector_stats(values: np.ndarray, dt: float):
    from physics import vector_statistics
    return vector_statistics(values, dt)


def render_summary_analysis(datasets: dict, info: dict):
    import pandas as pd
    from physics import data_quality
    menu = _head(PAGE_TITLES['render_summary_analysis'])
    tables = {}
    valid = _valid(datasets)
    st.markdown("#### Data Coverage")
    rows = []
    for k, df in valid.items():
        q = data_quality(df.index.values)
        nan = float(np.mean(~np.isfinite(df.to_numpy(dtype=np.float64)))) if df.size else 0.0
        rows.append({'Dataset': k, 'Samples': f"{len(df):,}",
                     'Cadence': f"{q['dt']:.4g} s" if q['dt'] >= 0.01 else f"{1 / q['dt']:.4g} /s",
                     'Duration': _duration_text(df.index[0], df.index[-1]) or f"{q['duration']:.3g} s",
                     'Coverage': f"{100 * q['coverage']:.1f} %", 'Gaps': q['gaps'],
                     'Longest gap': f"{q.get('longest_gap', 0):.3g} s", 'Missing values': f"{100 * nan:.2f} %"})
    tables["Data Coverage"] = pd.DataFrame(rows)
    st.dataframe(tables["Data Coverage"], hide_index=True, width="stretch")
    st.caption("A gap is a step longer than 1.5 times the median cadence. Coverage is the fraction of the "
               "interval with data.")

    vectors = {k: df for k, df in _lines(valid).items() if len(_components(df)) == 3 and not _is_position(df)}
    if vectors:
        st.markdown("#### Fluctuations of Vector Fields")
        rows = []
        for k, df in vectors.items():
            s = _vector_stats(np.ascontiguousarray(df[_components(df)].to_numpy(dtype=np.float64)), _cadence(df))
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

    for k in [k for k in valid if _is_position(valid[k])]:
        pos = valid[k].median() / R_E
        st.caption(f"Median position, {k}: X = {pos['X']:.1f}, Y = {pos['Y']:.1f}, Z = {pos['Z']:.1f} R_E "
                   f"({valid[k].attrs.get('coord', '')}), R = {pos['R']:.1f} R_E")

    st.markdown("#### Variables")
    rows = []
    for k, df in _lines(valid).items():
        dt = _cadence(df)
        for c in df.columns:
            try:
                s = _ext_stats(np.ascontiguousarray(df[c].to_numpy(dtype=np.float64)), dt)
            except ValueError:          # fewer than four samples
                continue
            rows.append({'Dataset': k, 'Variable': _col_name(c), 'Unit': df.attrs.get('unit', ''),
                         'Mean': f"{s['mean']:.4g}", 'σ': f"{s['std']:.4g}", 'Min': f"{s['min']:.4g}",
                         'Max': f"{s['max']:.4g}", 'Skewness': f"{s['skewness']:.2f}", 'Flatness': f"{s['flatness']:.2f}",
                         'τ_c [s]': f"{s['tau_c']:.3g}" if np.isfinite(s['tau_c']) else "> interval"})
    if rows:
        tables["Variables"] = pd.DataFrame(rows)
        st.dataframe(tables["Variables"], hide_index=True, width="stretch")

    if spectra := {k: df for k, df in valid.items() if df.attrs.get('kind') == 'spectrogram'}:
        st.markdown("#### Energy Spectrograms")
        rows = []
        for k, df in spectra.items():
            e = df.attrs.get('energies') or [np.nan]
            rows.append({'Dataset': k, 'Spectra': f"{len(df):,}", 'Channels': df.shape[1],
                         'Energy range': f"{np.nanmin(e):.3g} – {np.nanmax(e):.3g} {df.attrs.get('energy_unit', '')}",
                         'Cadence': f"{_cadence(df):.3g} s", 'Unit': df.attrs.get('unit', '')})
        tables["Energy Spectrograms"] = pd.DataFrame(rows)
        st.dataframe(tables["Energy Spectrograms"], hide_index=True, width="stretch")
    _download_tables(menu, tables)


def _download_tables(place, tables: dict):
    """One button with a list: each table as CSV, or all of them in one file with a section for each."""
    from export import tables_csv
    about = ", ".join(x for x in _request_summary(st.session_state.request, st.session_state.download_info.get('loaded')) if x)
    with place.popover("Download", icon=":material/download:", key="summary_download"):
        with st.container(key="download_list", gap=None):
            for name, table in tables.items():
                st.download_button(name, table.to_csv(index=False), f"mms_{name.lower().replace(' ', '_')}.csv",
                                   "text/csv", on_click="ignore", width="stretch", type="tertiary", key=f"dl_{name}")
        st.download_button("All Tables Together", tables_csv(tables, about), "mms_interval_tables.csv", "text/csv",
                           on_click="ignore", width="stretch", key="dl_all")


# ============================================================================
# Plasma parameters
# ============================================================================

_FPI_RATES = {'fast': "fast survey", 'brst': "burst"}


def _scalar_temperature(df):
    return (df['T_par'] + 2 * df['T_perp']) / 3


def _moment_products(probe: str, rate: str) -> list:
    """FPI products behind the plasma parameters: ion and electron density and temperature, ion velocity."""
    return [resolve('fpi', probe, rate, '', 'Number density'), resolve('fpi', probe, rate, '', 'Temperature'),
            resolve('fpi', probe, rate, 'dis-moms', 'Bulk velocity', '', 'gse')]


def _moments(probe: str, rate: str, trange: tuple):
    """(density, temperature, ion velocity) of FPI: the first two as {'DIS': series, 'DES': series}."""
    from downloader import in_parallel, load_products
    n, t, v = in_parallel(lambda products: load_products(products, list(trange)), _moment_products(probe, rate))
    if not {'DIS', 'DES'} <= set(n) or not {'DIS', 'DES'} <= set(t):
        raise ValueError("ion or electron moments missing")
    return {s: n[s]['N'] for s in n}, {s: _scalar_temperature(t[s]) for s in t}, v['DIS']


@st.cache_data(show_spinner=False, ttl=3600)
def _plasma_inputs(probe: str, trange: tuple):
    """Interval medians of |B| (FGM survey) and FPI moments (fast survey, else burst)."""
    from downloader import load_fgm
    fgm = load_fgm(list(trange), probe)
    errors = []
    for rate, word in _FPI_RATES.items():
        try:
            n, t, v = _moments(probe, rate, trange)
        except Exception as e:
            errors.append(f"{word}: {e}")
            continue
        med = lambda x: float(np.nanmedian(x))
        return dict(b=med(fgm['Bt']), n_i=med(n['DIS']), n_e=med(n['DES']), t_i=med(t['DIS']), t_e=med(t['DES']),
                    v=med(v['Vt']), v_vec=np.nanmean(v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), axis=0),
                    b_vec=np.nanmean(fgm[['Bx', 'By', 'Bz']].to_numpy(dtype=float), axis=0), rate=rate,
                    source=f"FGM survey and FPI {word} moments")
    raise ValueError("no FPI moments for this interval (" + "; ".join(errors) + ")")


_SCALE_MARKS = [('Ion gyrofrequency f_ci', 'f<sub>ci</sub>'), ('Taylor frequency of ρ_i', 'ρ<sub>i</sub>'),
                ('Taylor frequency of d_i', 'd<sub>i</sub>'), ('Lower hybrid frequency f_LH', 'f<sub>LH</sub>'),
                ('Taylor frequency of d_e', 'd<sub>e</sub>'), ('Taylor frequency of ρ_e', 'ρ<sub>e</sub>')]


def _plasma_params(info, compute: bool = False):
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


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _plasma_series(probe: str, trange: tuple, rate: str):
    """Every plasma parameter at the times of the FPI ion moments. Faster data (FGM, burst electrons) are averaged
    over each ion sample. Returns (frame, units, source); VAx, VAy, VAz are the Alfvén velocity in GSE."""
    import pandas as pd
    from downloader import load_fgm
    from physics import plasma_parameters, alfven_units
    n, t, v = _moments(probe, rate, trange)
    index = n['DIS'].index
    if len(index) < 2:
        raise ValueError(f"fewer than two FPI {_FPI_RATES[rate]} samples in this interval")
    b = _mean_over(index, load_fgm(list(trange), probe, 'brst' if rate == 'brst' else 'srvy')[['Bx', 'By', 'Bz', 'Bt']])
    gap = 1.5 * pd.Series(index).diff().median()

    def at(x):
        if len(x) > 1.5 * len(index):
            return _mean_over(index, x.to_frame())[:, 0]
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
            f"FPI {_FPI_RATES[rate]} moments and FGM {'burst' if rate == 'brst' else 'survey'}, faster data averaged over "
            "each ion sample")


def _mean_over(index, df) -> np.ndarray:
    """Means of a faster series over the samples of a slower one (edges half-way between them)."""
    t = index.values.astype('datetime64[ns]').astype('int64')
    edges = np.concatenate([[t[0] - (t[1] - t[0]) / 2], (t[1:] + t[:-1]) / 2, [t[-1] + (t[-1] - t[-2]) / 2]])
    slot = np.searchsorted(edges, df.index.values.astype('datetime64[ns]').astype('int64')) - 1
    v = df.to_numpy(dtype=float)
    ok = (slot >= 0) & (slot < len(t)) & np.all(np.isfinite(v), axis=1)
    count = np.bincount(slot[ok], minlength=len(t)).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.column_stack([np.bincount(slot[ok], weights=v[ok, j], minlength=len(t))
                                for j in range(v.shape[1])]) / count[:, None]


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
    sub = _subsample_df(frame[cols], points)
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
    except Exception as e:
        st.error(str(e))
        return
    empty = [n for n in chosen if not np.isfinite(frame[n]).any()]
    for n in empty:
        st.warning(f"{n}: no valid values in this interval")
    shown = [n for n in chosen if n not in empty]
    if not shown:
        return
    panels = [_plasma_panel(frame, units[n], n, params[n][0] if medians else None) for n in shown]
    _show(plot_stack(panels, title=_interval_title(probe, "Plasma Parameters", '', _span(frame, trange)),
                     panel_height=280 if len(shown) == 1 else 170), "plasma_parameters",
          scope=f"{probe}/{trange[0]}/{'/'.join(shown)}")
    with _details():
        cols = shown + (['VAx', 'VAy', 'VAz'] if _V_A in shown else [])
        table = frame[cols].rename(columns={n: f"{n} [{units[n]}]" if units.get(n) else n for n in shown}
                                   | {f"VA{c}": f"VA{c} GSE [km/s]" for c in 'xyz'})
        st.download_button("Download These Parameters (CSV)", table.to_csv(index_label='time'),
                           f"mms{probe}_plasma_parameters.csv", "text/csv", on_click="ignore", key=f"pp_csv{_suffix()}")
        st.caption(f"{_craft(probe)}, {source}, {len(frame):,} times. Dashed: the median from the table.")


def _known_plasma(info):
    """Plasma parameters of the interval, computed right away when their data are on this server already."""
    from downloader import plasma_data_cached
    if (done := _plasma_params(info)) or not info.get('probe') or not info.get('trange'):
        return done
    probe, trange = info['probe'], list(info['trange'])
    failed = st.session_state.setdefault('plasma_failed', set())
    if (probe, *trange) in failed or not plasma_data_cached(
            [p for group in _moment_products(probe, 'fast') for p in group], trange, probe):
        return None
    try:
        return _plasma_params(info, compute=True)
    except Exception:
        failed.add((probe, *trange))
        return None


def _compute_plasma_button(info, key: str, label: str = "Compute Plasma Parameters"):
    if st.button(label, key=key + _suffix()):
        try:
            with st.spinner("Loading FGM and FPI moments"):
                _plasma_params(info, compute=True)
            st.rerun()
        except Exception as e:
            st.error(str(e))


def render_plasma_page(datasets: dict, info: dict):
    if _server_only(info):
        return
    bar = _bar()
    info = _pick_context(bar, info, "pp_context")
    probe = info['probe']
    res = _known_plasma(info)
    if res is None:
        st.caption(f"Uses |B| from FGM and ion and electron moments from FPI on {_craft(probe)}, as medians over the "
                   "loaded interval. FPI fast survey moments are used, burst moments when fast survey is missing. They "
                   "are downloaded if not loaded already. Once computed, every parameter can also be plotted against "
                   "time.")
        _compute_plasma_button(info, "pp_compute")
        return
    inp, params = res
    names = list(params)
    groups = [("Plasma", names[:10]), ("Frequencies", names[10:15]), ("Lengths", names[15:19]),
              ("Taylor-Shifted Frequencies", names[19:])]
    pick_key = f"pp_chosen{_suffix()}"
    chosen = st.session_state.setdefault(pick_key, [])
    rates = {word.title(): rate for rate, word in _FPI_RATES.items()}
    rate = bar.segmented_control("Moments in the Plots", list(rates), default=_FPI_RATES[inp['rate']].title(), key=_k("pp_rate"),
                                 required=True, help="Fast survey: one value in 4.5 s. Burst: one in 0.15 s, only in burst "
                                                     "intervals. The table always shows the medians named at the bottom.")
    medians = bar.checkbox("Show Medians", value=True, key=_k("pp_medians"), help="Dashed line at the value of the table")
    st.caption("Click a parameter to plot it against time.")

    def _table(title, chunk, slot):
        st.markdown(f"**{title}**")
        with st.container(key=f"pp_rows_{slot}{_suffix()}"):
            for n in chunk:
                c_name, c_value = st.columns([5, 2], vertical_alignment="center", gap="small")
                on = n in chosen
                c_name.button(n, key=f"pp_btn_{n}{_suffix()}", type="primary" if on else "tertiary",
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
    with _details():
        _notes(f"{_craft(probe)}, {inp['source']}, medians over the interval. Proton-electron plasma. "
               "T = (T∥ + 2T⊥)/3, v_th = √(2kT/m), ρ = v_th/Ω_c, d = c/ω_p. The "
               "Taylor-shifted frequency f = |V_i| / 2πL puts a length L on the spacecraft-frame frequency axis; it "
               "holds when |V_i| ≫ V_A and fails in slow flows. Mark these frequencies on the PSD and wavelet pages. "
               "In the plots each value comes from the density, temperature, flow speed and field at that time, so the "
               "value of the table, computed from the medians of the interval, can differ slightly from the median of "
               "the curve. The Alfvén velocity V_A = B/√(μ₀ρ) is a vector along the magnetic field.")
        box = st.expander("Spacecraft Separation in Plasma Scales", type="compact", key=_k("quiet_separation"),
                          on_change="rerun")
        if box.open:
            with box:
                _render_separation(tuple(info['trange']), params)


def _render_separation(trange: tuple, params: dict):
    """The size of the tetrahedron in plasma scales."""
    try:
        with st.spinner("Loading the positions of the four spacecraft"):
            sep = float(_formation(trange)[0]['mean_sep'].median())
    except Exception as e:
        st.caption(f"The separation is not available ({e})")
        return
    names = ('Electron inertial length d_e', 'Electron gyroradius ρ_e', 'Ion inertial length d_i', 'Ion gyroradius ρ_i')
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(_table_html([(f"Separation / {_html_symbol(n.split()[-1])}", f"{sep / params[n][0]:.3g}") for n in names]),
                unsafe_allow_html=True)
    c2.caption(f"Mean separation {sep:.1f} km. Below 1 the tetrahedron resolves that scale; gradient and curlometer "
               "estimates need separations smaller than the structure.")


# ============================================================================
# Power spectral density
# ============================================================================

def _psd_kind(df) -> tuple:
    """(nominal sampling frequency or 0, longest segment). FSM and EDP burst data reach down to DC at 8192
    samples/s: only long segments show their inertial range."""
    a = df.attrs
    return (128.0 if a.get('instrument') == 'FGM' and a.get('rate') == 'brst' else 0.0,
            1 << 17 if a.get('instrument') in ('FSM', 'EDP') and a.get('rate') == 'brst' else 1 << 14)


def _psd_of(df, col):
    """Welch PSD of one column, or of the trace (sum over the vector components)."""
    t, cols = df.index.values.astype('datetime64[ns]'), _components(df) if col == "Trace" else [col]
    if len(cols) > 1:       # the same samples for every component, so their spectra can be added
        ok = np.all(np.isfinite(df[cols].to_numpy()), axis=1)
        if not ok.all():
            df, t = df[ok], t[ok]
    total = None
    for c in cols:
        r = cached_psd(df[c].values, t, *_psd_kind(df))
        total = r if total is None else replace(total, power=total.power + r.power)
    return total


_RANGE_RULES = (
    "Ranges are named from where they sit, not from their slope. The energy-containing range lies below 1/2πτ_c (τ_c, the "
    "correlation time) and the inertial range between it and the ion break. In a flow faster than 2 V_A the break is "
    "expected at the Taylor-shifted frequency of the larger of ρ_i and d_i (Chen et al. 2014). In slower flows, as in "
    "the magnetotail, Taylor's hypothesis fails and the break is seen near the proton gyrofrequency f_ci (Kozak et "
    "al. 2018). Above it is the sub-ion (kinetic) range (Alexandrova et al. 2009) and, beyond the Taylor-shifted ρ_e, the "
    "sub-electron range (Alexandrova et al. 2012; Sahraoui et al. 2013). A range without a clear majority on one side of "
    "a break is a transition (Sahraoui et al. 2010; Kiyani et al. 2015). A range starting above 0.4 of the Nyquist "
    "frequency is instrument roll-off.")


# Slopes to look for: name -> index
_SLOPES = {"−1, energy-containing": -1.0, "−3/2, Iroshnikov–Kraichnan": -1.5, "−5/3, Kolmogorov": -5 / 3,
           "−2, along the field": -2.0, "−7/3, kinetic Alfvén waves": -7 / 3,
           "−8/3, intermittent kinetic Alfvén waves": -8 / 3, "Other": None}


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def _clean_spectrum(f: np.ndarray, p: np.ndarray):
    from physics import without_lines
    return without_lines(f, p)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _corr_freq_cached(values: np.ndarray, dt: float):
    from physics import correlation_time
    tau = correlation_time(values, dt)
    return 1.0 / (2 * np.pi * tau) if np.isfinite(tau) and tau > 0 else None


def _corr_freq(df, col):
    x = df[_components(df) if col == "Trace" else [col]].to_numpy(dtype=np.float64)
    step = len(x) // 200_000 if len(x) > 400_000 else 1
    x = x[::step]
    dt = float(np.median(np.diff(df.index.values[::step]).astype('timedelta64[ns]').astype(np.int64))) / 1e9
    return _corr_freq_cached(x, dt) if dt > 0 else None


def _manual_ranges(place, f, p, lo: float, hi: float, name: str) -> list:
    """Ranges typed by the user: a column with two boxes for each. They start with the automatic ranges."""
    from physics import spectral_breaks
    limits = float(f[0]), float(f[-1])
    found = spectral_breaks(f, p, max_ranges=3, f_lo=lo, f_hi=hi)
    n = place.selectbox("Number of Ranges", [1, 2, 3, 4, 5], index=max(0, len(found) - 1), key=_k(f"psd_n_{name}"), width=160)
    start = spectral_breaks(f, p, max_ranges=int(n), min_slope_change=0.0, f_lo=lo, f_hi=hi)
    if len(start) != n:              # not that many ranges in this spectrum: equal parts
        edges = np.geomspace(lo, hi, n + 1)
        start = list(zip(edges[:-1], edges[1:]))
    row, out = _bar("ranges"), []
    for i, (a, b) in enumerate(start):
        column = row.container(width=170)
        a = _number(column, f"Range {i + 1} from", _k(f"psd_{n}_{i}a_{name}"), *limits, a, "Hz", 170)
        b = _number(column, f"Range {i + 1} to", _k(f"psd_{n}_{i}b_{name}"), *limits, b, "Hz", 170)
        if a < b:
            out.append((a, b))
        else:
            st.error(f"Range {i + 1}: the first frequency must be below the second")
    return sorted(out)


def render_psd_analysis(datasets: dict, info: dict):
    from physics import spectral_breaks, fit_range, fit_limits, noise_spectrum, name_range, find_target_alpha_range, \
        ion_break_frequency
    from plots import psd_ranges_plot
    valid = _valid(datasets)
    keys = sorted(valid, key=lambda k: (valid[k].attrs.get('label') not in ('B', 'E'), _is_position(valid[k])))
    bar = _bar()
    key = _pick_dataset(bar, keys, "psd_dataset")
    df = valid[key]
    info = _info_of(df, info)
    col = _pick_variable(bar, df, "psd_col", _variable_order(df, "Trace"), len(keys))
    try:
        with _timed("PSD"):
            psd = _psd_of(df, col)
    except Exception as e:
        st.error(f"No spectrum: {e}")
        return
    f, p = psd.frequencies, psd.power
    ok = (f > 0) & np.isfinite(p) & (p > 0)
    f, p = f[ok], p[ok]
    if len(f) < 10:
        st.error("Too few frequencies for a spectrum. Load a longer interval or a higher data rate.")
        return
    instrument = df.attrs.get('instrument', '')
    parts = len(_components(df)) if col == "Trace" else 1
    noise = noise_spectrum(instrument, f, parts)
    # Fits leave out interference lines such as the spin tone
    ff, pp = _clean_spectrum(f, p)
    lo0, hi0, why = fit_limits(ff, pp, psd.sampling_frequency / 2, noise_spectrum(instrument, ff, parts),
                               instrument == 'SCM')

    plasma = _known_plasma(info)
    ion_f = electron_f = mach = None
    if plasma:
        val = lambda name: float(plasma[1][name][0])
        mach = val('Alfvén Mach number V/V_A')
        ion_f = ion_break_frequency(val('Ion gyrofrequency f_ci'), val('Taylor frequency of ρ_i'),
                                    val('Taylor frequency of d_i'), mach)[0]
        if mach >= 2:                  # Taylor's hypothesis holds
            electron_f = val('Taylor frequency of ρ_e')
            electron_f = electron_f if np.isfinite(electron_f) and electron_f > 0 else val('Taylor frequency of d_e')
    # The search coil has no signal below 1 Hz, so its correlation time is that of its filter
    f_corr = _corr_freq(df, col) if instrument != 'SCM' else None

    name = f"{key}_{col}"
    row = _bar("fit")
    mode = row.segmented_control("Spectral Ranges", ["Automatic", "Manual", "Find a Slope", "None"],
                                 default="Automatic", key=_k("psd_fit_mode"), required=True)
    ranges, target = [], None
    if mode == "Automatic":
        k = row.selectbox("Up to N Ranges", [1, 2, 3, 4, 5], index=2, key=_k("psd_nranges"), width=160,
                          help="The number that describes the spectrum best is chosen, up to N. Neighboring ranges "
                               "differ by at least 0.4 in slope.")
        lo = _number(row, "Fit from", _k(f"psd_lo_{name}"), f[0], f[-1], lo0, "Hz", 120)
        hi = _number(row, "Fit to", _k(f"psd_hi_{name}"), f[0], f[-1], hi0, "Hz", 120,
                     help=f"Starts at {why}. Above it the slope is not that of the plasma.")
        if lo < hi:
            ranges = spectral_breaks(ff, pp, max_ranges=int(k), f_lo=lo, f_hi=hi)
            if not ranges:
                st.error("No spectrum between these frequencies")
        else:
            st.error("Fit from must be below Fit to")
    elif mode == "Manual":
        ranges = _manual_ranges(row, ff, pp, lo0, hi0, name)
    elif mode == "Find a Slope":
        target = row.selectbox("Slope α", list(_SLOPES), index=2, key=_k("psd_slope"), width=270)
        alpha_t = _SLOPES[target]
        if alpha_t is None:
            alpha_t = row.number_input("α", -8.0, 2.0, -5 / 3, 0.1, format="%.2f", key=_k("psd_target_alpha"), width=120)
        within = row.number_input("Within ±", 0.05, 0.5, 0.1, 0.05, format="%.2f", key=_k("psd_target_tol"), width=120,
                                  help="Finds the widest part of the spectrum, at least 0.3 decades, whose fitted "
                                       "index is this close to α")
        inside = (ff >= lo0) & (ff <= hi0)
        try:
            a, b, _ = find_target_alpha_range(ff[inside], pp[inside], alpha_t, within)
            ranges = [(float(a), float(b))]
        except Exception as e:
            st.info(str(e)[:1].upper() + str(e)[1:])
    with _options(row):
        mark = st.checkbox("Plasma Scales and Noise", value=True, key=_k("pp_mark"),
                           help="Frequencies of the plasma scales and the noise level of the instrument")
        refs = st.checkbox("Reference Slopes", key=_k("psd_refs"), help="−5/3 and −8/3 guide lines")

    fits = []
    for lo, hi in ranges:
        try:
            a, err, amp = fit_range(ff, pp, lo, hi)
        except ValueError as e:
            st.warning(f"Not fitted, {lo:.3g} to {hi:.3g} Hz: {e}")
            continue
        fits.append(dict(lo=lo, hi=hi, alpha=a, err=err, amp=amp))
    for i, fit in enumerate(fits):
        fit['name'] = f"Slope near {target.split(',')[0]}" if target and target != "Other" else "Fit" if target else \
            name_range(fit['alpha'], fit['lo'], fit['hi'], i, len(fits), f_corr, ion_f, electron_f,
                       fits[i - 1]['alpha'] if i else None, psd.sampling_frequency / 2)

    scales = []
    if mark and plasma:
        known = ('Ion gyrofrequency f_ci', 'Lower hybrid frequency f_LH')
        scales = [(lbl, plasma[1][n_][0]) for n_, lbl in _SCALE_MARKS if mach >= 2 or n_ in known]
    if mark and f_corr and f_corr > f[0]:
        scales = [('1/2πτ<sub>c</sub>', f_corr)] + scales
    probe = df.attrs.get('probe')
    coord = _coord_of(df, col)
    title = _interval_title(probe, f"{_source(key, df)} {_var_label(df, col)}", coord, _span(df))
    _show(psd_ranges_plot(f, p, _psd_unit(df.attrs.get('unit', '')), fits, scales=scales, title=title, show_refs=refs,
                          noise=noise if mark else None), "psd", scope=f"{key}/{col}",
          label=f"{key}, {_var_label(df, col)}")
    with _details():
        _psd_details(key, df, info, plasma, psd, fits, mode, mach, (float(f[0]), float(f[-1])), len(f) - len(ff))
    if df.attrs.get('label') == 'B' and len(_components(df)) == 3:
        with _STAGE.under[_PLOT]:
            box = st.expander("Anisotropy of B", icon=":material/swap_vert:", key=_k("psd_aniso"), on_change="rerun")
            if box.open:
                with box:
                    _render_anisotropy(df, _components(df), plasma, scales, probe, df.attrs.get('coord', ''))


def _psd_details(key, df, info, plasma, psd, fits, mode, mach, limits, lines: int):
    """Fitted ranges and how the spectrum was made, beside the figure."""
    from physics import RANGE_TYPICAL
    from plots import RANGE_COLORS, _minus
    if fits:
        rows = ""
        for i, x in enumerate(fits):
            again = any(y['name'] == x['name'] for y in fits[:i])
            usual = RANGE_TYPICAL.get(x['name'], '') if df.attrs.get('unit') == 'nT' and not again else ''
            rows += (f"<tr><td><i style='background:{RANGE_COLORS[i % 5]}'></i>{x['name']}"
                     f"<small>{x['lo']:.3g} to {x['hi']:.3g} Hz, {np.log10(x['hi'] / x['lo']):.1f} decades"
                     + (f"<br>Usual: {usual}" if usual else "") + "</small></td>"
                     f"<td>{_minus(x['alpha'])} ± {x['err']:.2f}</td></tr>")
        st.markdown(f"<table class='lab-fits'><tr><th>Range</th><th>Slope α</th></tr>{rows}</table>",
                    unsafe_allow_html=True)
        breaks = [b['lo'] for a, b in zip(fits, fits[1:]) if b['lo'] <= a['hi'] * 1.02]
        if breaks:
            txt = ", ".join(f"{b:.3g} Hz" for b in breaks)
            if plasma:
                val = {n_: plasma[1][k_][0] for n_, k_ in (('f_ci', 'Ion gyrofrequency f_ci'),) + (
                    (('f(ρ_i)', 'Taylor frequency of ρ_i'), ('f(d_i)', 'Taylor frequency of d_i')) if mach >= 2 else ())}
                near = lambda b: min(val.items(), key=lambda kv: abs(np.log10(b / kv[1])))
                txt = ", ".join(f"{b:.3g} Hz = {b / near(b)[1]:.2g} {near(b)[0]}" for b in breaks)
            st.caption(f"Breaks: {txt}")
    if mode in ("Automatic", "Manual") and not plasma and info['trange']:
        st.caption("Without the plasma parameters of this interval the ranges are only numbered and the scales are "
                   "not marked.")
        _compute_plasma_button(info, "pp_compute_psd", "Compute Them (downloads FPI moments)")
    elif plasma and mach < 2:
        st.caption(f"Slow flow, V/V_A = {mach:.2g}: Taylor's hypothesis does not hold, so f_ci marks the ion scales "
                   "and lengths are not put on the frequency axis. The electron break has no known place then, so a sub-ion "
                   "range can reach into electron scales.")
    coord = _coord_of(df)
    st.caption(f"{_dataset_line(key, df, info)}{f', {coord}' if coord else ''}")
    _notes(f"Welch (1967) method: Hann window, {psd.nperseg:,}-sample segments overlapping by half, "
           f"{psd.n_segments:,} averaged, sampling {psd.sampling_frequency:.4g} Hz, resolution "
           f"Δf = {psd.sampling_frequency / psd.nperseg:.3g} Hz, {limits[0]:.3g} to {limits[1]:.3g} Hz."
           + (" Ranges are fitted on the spectrum averaged in 20 log-spaced bins per decade, so every decade weighs the "
              "same; ± is the standard error of the slope. Breaks sit where neighboring lines cross. Lines more than 6 "
              f"times above their surroundings, such as the spin tone, are left out of the fit ({lines} "
              f"point{'s' if lines != 1 else ''} here) but are drawn. The automatic fit ends at 0.75 of the Nyquist "
              "frequency, or where the spectrum is within 3 times the instrument noise: 5 pT/√Hz at 1 Hz for FGM (Russell "
              "et al. 2016), 2 pT/√Hz at 10 Hz for SCM (Le Contel et al. 2016), and at higher frequencies the floor seen "
              "in quiet burst data." if fits else "")
           + (" " + _RANGE_RULES if fits and mode in ("Automatic", "Manual") else ""))


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _anisotropy(values: np.ndarray):
    from physics import variance_anisotropy
    return variance_anisotropy(values)


def _beside(width: int, name: str) -> tuple:
    """A place for a figure of a fixed width, and the rest of the line for its table."""
    row = st.container(horizontal=True, gap="medium")
    return row.container(width=width), row.container(width="stretch", key=f"beside_{name}")


def _render_anisotropy(df, comps, plasma, scales, probe, coord):
    import plotly.graph_objects as go
    from physics import angle_deg, field_aligned, log_bin_spectrum
    from plots import lab_style, auto_legend, PSD_WIDTH
    values = np.ascontiguousarray(df[comps].to_numpy(dtype=np.float64))
    a = _anisotropy(values)
    theta, note = None, ""
    if plasma and plasma[0].get('v_vec') is not None and np.all(np.isfinite(plasma[0]['v_vec'])):
        b_mean = a['e_par'] if coord == 'GSE' else plasma[0]['b_vec']
        theta = angle_deg(b_mean, plasma[0]['v_vec'])
        if theta >= 60:
            note = ("The flow is close to perpendicular to the field, so the spacecraft samples mostly k⊥: the "
                    "spectral index is that of the perpendicular spectrum, near −5/3 in the inertial range.")
        elif theta <= 30:
            note = ("The flow is close to parallel to the field, so the spacecraft samples mostly k∥, where critical "
                    "balance predicts a steeper spectrum near −2 (Horbury et al. 2008; Podesta 2009).")
        else:
            note = ("At intermediate θ_BV the spacecraft samples a mixture of k⊥ and k∥ (Horbury et al. 2008; "
                    "Chen et al. 2011).")
    rows = [("Variance anisotropy σ²<sub>⊥</sub>/σ²<sub>∥</sub>", f"{a['A']:.3g}"),
            ("Compressibility σ²(|B|)/Σσ²(B<sub>i</sub>)", f"{a['C']:.3g}"),
            ("δB/B₀", f"{a['dB_B0']:.3g}"), ("|⟨B⟩|", f"{a['B0']:.3g} nT"),
            ("θ<sub>BV</sub> (mean field to mean ion flow)", f"{theta:.0f}°" if theta is not None
             else "<span class='word'>needs the plasma parameters</span>")]
    left, right = _beside(PSD_WIDTH, f"aniso{_suffix()}")
    right.markdown(_table_html(rows), unsafe_allow_html=True)
    right.caption("Fluctuations about the interval mean field ⟨B⟩. σ²⊥/σ²∥ is 2 for isotropic fluctuations and ≫ 2 "
               "for transverse, Alfvénic ones. The compressibility is near 0 for incompressible, Alfvénic "
               "fluctuations and rises with compressive content. " + note)
    e_par, e1, e2 = field_aligned(values)
    t = df.index.values.astype('datetime64[ns]')
    kind = _psd_kind(df)
    p_par = cached_psd(values @ e_par, t, *kind)
    p_perp = cached_psd(values @ e1, t, *kind).power + cached_psd(values @ e2, t, *kind).power
    f = p_par.frequencies
    ok = (f > 0) & (p_par.power > 0) & (p_perp > 0)
    lf, lpar = log_bin_spectrum(f[ok], p_par.power[ok])
    _, lperp = log_bin_spectrum(f[ok], p_perp[ok])
    fb = 10 ** lf
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fb, y=10 ** (lperp - lpar), mode='lines', name="P<sub>⊥</sub>/P<sub>∥</sub>",
                             line=dict(color='black', width=2)))
    fig.add_trace(go.Scatter(x=fb, y=10 ** lpar / (10 ** lpar + 10 ** lperp), mode='lines',
                             name="P<sub>∥</sub>/(P<sub>∥</sub> + P<sub>⊥</sub>)", line=dict(color='#d62728', width=1.6)))
    fig.add_hline(y=2, line=dict(color='#888', dash='dash', width=1))
    for lbl, fv in scales:
        if fb[0] <= fv <= fb[-1]:
            fig.add_vline(x=fv, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(fv), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=460, xtitle="Frequency [Hz]", ytitle="Ratio", logx=True, logy=True,
              title=_interval_title(probe, "Anisotropy of B", coord, _span(df)))
    fig.update_yaxes(dtick='D2')
    fig.update_layout(width=PSD_WIDTH, title_font_size=16)
    with left:
        _show(auto_legend(fig, width=PSD_WIDTH), "anisotropy", scope=f"{probe}/{coord}", alone=True)
    right.caption("P⊥/P∥ above 2: transverse fluctuations dominate at that frequency. One global mean field is used, "
               "so low frequencies mix in the rotation of the field itself.")


# ============================================================================
# Wavelet spectrogram
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=4)      # about 20 MB each
def _wavelet(values: np.ndarray, dt: float, f_lo: float, f_hi: float, n_freq: int):
    from physics import morlet_cwt_power, cone_of_influence
    freqs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_freq)
    return freqs, morlet_cwt_power(values, dt, freqs), cone_of_influence(len(values), dt)


def _wavelet_input(df, cols, max_samples: int = 1 << 16):
    """(times, values, dt, block) on a uniform grid, averaged in blocks so that at most max_samples remain."""
    import warnings
    import pandas as pd
    _, grid, dt = _on_grid(df, cols)
    factor = int(np.ceil(len(grid) / max_samples))
    if factor > 1:
        n = len(grid) // factor * factor
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            values = np.nanmean(grid[:n].reshape(-1, factor, len(cols)), axis=1)
    else:
        values = grid
    t0 = df.index.values[0].astype('datetime64[ns]').astype('int64')
    times = pd.to_datetime(t0 + (np.arange(len(values)) * factor + (factor - 1) / 2) * dt * 1e9)
    return times, np.ascontiguousarray(values, dtype=np.float64), float(dt * factor), factor


def _wavelet_marks(info) -> list:
    """[(label, frequency)] of f_ci, f_LH, f_ce/2 and f_ce once the plasma parameters are known."""
    plasma = _plasma_params(info)
    if not plasma:
        return []
    prm = plasma[1]
    f_ce = prm['Electron gyrofrequency f_ce'][0]
    return [('f<sub>ci</sub>', prm['Ion gyrofrequency f_ci'][0]),
            ('f<sub>LH</sub>', prm['Lower hybrid frequency f_LH'][0]), ('f<sub>ce</sub>/2', f_ce / 2),
            ('f<sub>ce</sub>', f_ce)]


def _marks_text(marks: list, f_lo: float, f_hi: float) -> str:
    """Values of the marked frequencies, and which of them lie outside the plot."""
    plain = lambda lbl: re.sub(r'<sub>(.*?)</sub>', r'_\1', lbl)
    inside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if f_lo <= f <= f_hi]
    outside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if not f_lo <= f <= f_hi]
    return " ".join(x for x in (f"Marked: {', '.join(inside)}." if inside else "",
                                f"Outside the frequency range shown: {', '.join(outside)}." if outside else "") if x)


def render_wavelet_analysis(datasets: dict, info: dict):
    from plots import wavelet_figure, COMPONENT_COLORS
    lines = _series(datasets)
    if not lines:
        st.info("Wavelet spectrograms need a time series (B, E, V).")
        return
    bar = _bar()
    key = _pick_dataset(bar, list(lines), "wav_dataset")
    df = lines[key]
    info = _info_of(df, info)
    comps = _components(df)
    col = _pick_variable(bar, df, "wav_col", _variable_order(df, "Trace"), len(lines))
    cols = comps if col == "Trace" else [col]
    times, values, dt, factor = _wavelet_input(df, cols)
    duration = len(values) * dt
    f_nyq = 0.5 / dt
    if (n_ok := int(np.all(np.isfinite(values), axis=1).sum())) < 32:
        st.error(f"Too few valid samples ({n_ok}): the wavelet transform needs at least 32. Load a longer interval or a "
                 "higher data rate.")
        return
    f_lo = _number(bar, "Lowest", _k(f"wav_flo_{key}"), 1 / duration, f_nyq, 4 / duration, "Hz", 130)
    f_hi = _number(bar, "Highest", _k(f"wav_fhi_{key}"), 1 / duration, f_nyq, f_nyq * 0.8, "Hz", 130)
    with _options(bar):
        with_series = st.checkbox("Time Series Above", value=True, key=_k("wav_series"))
        mark = st.checkbox("Mark $f_{ci}$, $f_{LH}$, $f_{ce}$", value=True, key=_k("wav_mark"))
        normalize = st.checkbox("Relative to Mean", key=_k("wav_norm"),
                                help="Divide each frequency by its time average, so short wave bursts stand out")
        n_freq = st.number_input("Number of Frequencies", 30, 160, 80, 10, key=_k("wav_nf"))
    if f_hi <= f_lo:
        st.error("The highest frequency must be above the lowest")
        return
    try:
        with st.spinner("Computing the wavelet transform"), _timed("Wavelet"):
            freqs, power, coi = _wavelet(values, dt, float(f_lo), float(f_hi), int(n_freq))
    except Exception as e:
        st.error(f"Wavelet transform failed: {e}")
        return
    gap = ~np.all(np.isfinite(values), axis=1)
    if gap.any():
        power = power.copy()
        power[:, gap] = np.nan
    if mark:
        _known_plasma(info)
    marks = _wavelet_marks(info) if mark else []
    if mark and not marks and info['trange']:
        st.caption("Frequencies f_ci, f_LH and f_ce need the plasma parameters of this interval.")
        _compute_plasma_button(info, "pp_compute_wav")
    plot_df = _subsampled(key, df, 20_000)
    series_cols = [c for c in df.columns if c in cols or _is_magnitude(df, c)]
    series = [(_symbol(df, c), plot_df[c],
               '#000000' if _is_magnitude(df, c) else COMPONENT_COLORS[i % 3])
              for i, c in enumerate(series_cols)]
    probe = df.attrs.get('probe')
    coord = _coord_of(df, col)
    fig = wavelet_figure(times, freqs, power, coi, series=series if with_series else None,
                         series_label=f"{df.attrs.get('label', key)} {coord}".strip(), unit=df.attrs.get('unit', ''),
                         psd_units=_psd_unit(df.attrs.get('unit', '')), marks=marks, normalize=normalize,
                         title=_interval_title(probe, f"{_source(key, df)} {_var_label(df, col)}",
                                               coord, _span(df)))
    _show(fig, "wavelet", scope=f"{key}/{col}{'/relative' if normalize else ''}")
    with _details():
        st.caption(" ".join(x for x in (_marks_text(marks, float(f_lo), float(f_hi)) if marks else "",
                                        _dataset_line(key, df, info)) if x))
        _notes(f"Morlet wavelet (ω₀ = 6, Torrence and Compo 1998), {len(freqs)} log-spaced frequencies. Power is "
               "scaled to a one-sided PSD (2Δt|W|²), comparable with the Welch spectrum. Pale area: cone of "
               "influence; data gaps are left blank."
               + (f" Data averaged in blocks of {factor} samples to {1 / dt:.4g} samples/s before the transform."
                  if factor > 1 else ""))


# ============================================================================
# PDF and moments
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=128)
def _ext_stats(values: np.ndarray, dt: float):
    from physics import extended_statistics
    return extended_statistics(values, dt)


def _turbulence_intensity(df, col, s: dict) -> list:
    """Ti = 100 σ/|⟨x⟩| (Fuchs et al. 2022) for the variable, and for the vector when there is one."""
    mean, std = s['mean'], s['std']
    rows = [(f"Turbulence intensity Ti of {_symbol(df, col)}",
             f"{100 * std / abs(mean):.3g} %" if mean and abs(mean) > 0.2 * std else "undefined: mean close to zero")]
    comps = _components(df)
    if df.attrs.get('kind') == 'vector' and len(comps) >= 3:
        v = df[comps[:3]].to_numpy(dtype=np.float64)
        v = v[np.all(np.isfinite(v), axis=1)]
        if len(v) > 3:
            b0 = float(np.linalg.norm(v.mean(axis=0)))
            db = float(np.sqrt(np.sum(v.var(axis=0, ddof=1))))
            rows.append((f"Ti of {_var_label(df, 'Trace').removeprefix('trace of ')} (all components)",
                         f"{100 * db / b0:.3g} %" if b0 > 0.2 * db else "undefined: mean field close to zero"))
    return rows


def _stats_html(s: dict, unit: str, extra=None) -> str:
    u = f" {unit}" if unit else ""
    g = lambda v: f"{v:.4g}"
    groups = [("Location", [("Mean", g(s['mean']) + u), ("Median", g(s['median']) + u)]),
              ("Spread", [("Standard deviation σ", g(s['std']) + u), ("RMS", g(s['rms']) + u),
                          ("Interquartile range", g(s['iqr']) + u), ("Robust σ (1.4826 MAD)", g(s['mad']) + u)])]
    if extra:
        groups.append(("Turbulence intensity", extra))
    groups += [
        ("Shape", [("Skewness", f"{s['skewness']:.3f} ± {s['skew_err']:.2f}"),
                   ("Flatness (kurtosis)", f"{s['flatness']:.3f} ± {s['flat_err']:.2f}"),
                   ("Excess kurtosis", f"{s['flatness'] - 3:.3f}")]),
        ("Range", [("Minimum", g(s['min']) + u), ("1st / 99th percentile", f"{g(s['p1'])} / {g(s['p99'])}"),
                   ("5th / 95th percentile", f"{g(s['p5'])} / {g(s['p95'])}"), ("Maximum", g(s['max']) + u)]),
        ("Sampling", [("Samples", f"{s['n']:,}"), ("Missing (NaN)", f"{s['n_nan']:,}"),
                      ("Correlation time τ_c", f"{s['tau_c']:.3g} s" if np.isfinite(s['tau_c']) else "longer than the interval"),
                      ("Independent samples T/τ_c", f"{s['n_eff']:.0f}" if np.isfinite(s['n_eff']) else "< 1"),
                      ("Standard error of the mean", g(s['sem']) + u if np.isfinite(s['sem']) else "n/a")]),
    ]
    body = "".join(f"<tr class='grp'><td colspan='2'>{title}</td></tr>"
                   + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows) for title, rows in groups)
    return f"<table class='lab-stats'>{body}</table>"


def render_pdf_analysis(datasets: dict, info: dict):
    import plotly.graph_objects as go
    from physics import KERNELS, histogram, kde_binned
    from plots import lab_style, auto_legend
    lines = _lines(datasets) or _valid(datasets)
    keys = list(lines)
    bar = _bar()
    key = _pick_dataset(bar, keys, "pdf_dataset")
    df = lines[key]
    col = _pick_variable(bar, df, "pdf_col", _variable_order(df), len(keys))
    quantity = bar.segmented_control("Quantity", ["Values", "Increments"], default="Values", key=_k("pdf_quantity"),
                                     required=True, help="Increments δx(τ) = x(t + τ) − x(t); their PDFs grow heavy "
                                                         "tails at small τ in intermittent turbulence.")
    dt = _cadence(df)
    unit = df.attrs.get('unit', '')
    name = _symbol(df, col)
    if quantity == "Increments":
        raw = _on_grid(df, [col])[1][:, 0]
        max_lag = max(2, min(len(raw) // 10, 5000))
        _clamp_state(_k("pdf_lag"), 1, max_lag)
        lag = bar.slider("Lag τ [samples]", 1, max_lag, 1, key=_k("pdf_lag"), width=130)
        x = raw[lag:] - raw[:-lag]
        name = f"δ{name}(τ = {lag * dt:.3g} s)"
    else:
        x = df[col].to_numpy(dtype=np.float64)
    finite = x[np.isfinite(x)]
    if len(finite) < 10:
        st.error(f"Too few valid samples ({len(finite)}): a PDF needs at least 10")
        return
    if np.ptp(finite) == 0:
        st.error(f"This variable has the same value, {finite[0]:.4g}, in every sample: there is no distribution to show")
        return
    plot_type = bar.segmented_control("Estimate", ["Histogram", "Kernel", "Both"], default="Histogram",
                                      key=_k("pdf_type"), required=True)
    kernel, bw = 'gaussian', 1.0
    with _options(bar):
        bins = st.slider("Bins", 20, 300, 80, key=_k("pdf_bins"))
        if plot_type != "Histogram":
            kernel = st.selectbox("Kernel", list(KERNELS), key=_k("pdf_kernel"), format_func=KERNELS.get,
                                  help="Shape of the small bump that stands for each sample. All kernels have the same "
                                       "width (standard deviation h), so the choice changes little.")
            bw = st.select_slider("Bandwidth ×", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], value=1.0, key=_k("pdf_bw"),
                                  help="Multiplies the bandwidth h of Silverman's rule of thumb. Larger is smoother.")
        logy = st.checkbox("Log Y", value=True, key=_k("pdf_logy"))
        gauss = st.checkbox("Gaussian", value=True, key=_k("pdf_gauss"), help="Gaussian with the same mean and σ")
        standard = st.checkbox("Standardize", key=_k("pdf_std"), help="Plot (x − mean)/σ, so shapes can be compared")
    mu, sd = float(np.mean(finite)), float(np.std(finite))
    xs = (finite - mu) / sd if standard and sd > 0 else finite
    fig = go.Figure()
    if plot_type in ("Histogram", "Both"):
        centers, density, width = histogram(xs, bins)
        fig.add_trace(go.Bar(x=centers, y=np.where(density > 0, density, np.nan), name='Histogram', width=width or None,
                             marker_color='#1f77b4', opacity=0.55 if plot_type == "Both" else 0.85))
    if plot_type != "Histogram":
        gx, gy, hw = kde_binned(xs, kernel, bw)
        fig.add_trace(go.Scatter(x=gx, y=np.where(gy > 0, gy, np.nan), mode='lines',
                                 name=f"{KERNELS[kernel]} kernel, h = {hw:.3g}", line=dict(color='#d62728', width=2.2)))
    if gauss:
        m0, s0 = (0.0, 1.0) if standard else (mu, sd)
        gx = np.linspace(xs.min(), xs.max(), 400)
        fig.add_trace(go.Scatter(x=gx, y=np.exp(-0.5 * ((gx - m0) / s0) ** 2) / (s0 * np.sqrt(2 * np.pi)),
                                 mode='lines', name='Gaussian', line=dict(color='black', width=1.5, dash='dash')))
    lab_style(fig, height=520, xtitle=f"({name} − mean) / σ" if standard else name + (f" [{unit}]" if unit else ""),
              ytitle="Probability density", logy=logy,
              title=_interval_title(df.attrs.get('probe'), _source(key, df), _coord_of(df, col), _span(df)))
    if logy:
        h_floor = 1.0 / (len(xs) * (np.ptp(xs) / bins or 1.0))
        top = max(np.nanmax(np.asarray(t.y, dtype=float)) for t in fig.data if t.y is not None)
        fig.update_yaxes(dtick=None, range=[np.log10(h_floor / 2), np.log10(top * 2)])
    fig.update_layout(bargap=0, hovermode='x unified')
    _show(auto_legend(fig, width=520), "pdf", scope=f"{key}/{col}/{quantity}{'/standardized' if standard else ''}",
          label=name)
    with _details():
        try:
            s = _ext_stats(np.ascontiguousarray(x), dt)
            extra = _turbulence_intensity(df, col, s) if quantity == "Values" else None
            st.markdown(_stats_html(s, unit, extra), unsafe_allow_html=True)
            _notes("Gaussian: skewness 0, flatness 3. Uncertainties of skewness and flatness are √(6/N) and "
                   "√(24/N) with N = T/τ_c, the number of independent samples. τ_c is where the "
                   "autocorrelation falls to 1/e."
                   + (" Turbulence intensity Ti = 100 σ/|⟨x⟩| (Fuchs et al. 2022, Phys. Fluids 34, 101801)."
                      if extra else ""))
        except Exception as e:
            st.error(f"Statistics: {e}")


# ============================================================================
# Structure functions and scale-dependent kurtosis
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _sf(values: np.ndarray, max_lag: int, n_lags: int):
    from physics import structure_functions, log_lags
    lags = log_lags(len(values), max_lag, n_lags)
    return lags, structure_functions(values, lags)


def render_sf_analysis(datasets: dict, info: dict):
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend, gaussian_line, RANGE_COLORS, COMPONENT_COLORS
    lines = _series(datasets)
    if not lines:
        st.info("Needs a time series dataset")
        return
    bar = _bar()
    key = _pick_dataset(bar, list(lines), "sf_dataset")
    df = lines[key]
    comps = _components(df)
    col = _pick_variable(bar, df, "sf_col", (["Vector"] if len(comps) >= 2 else []) + _variable_order(df),
                         len(lines))
    dt = _cadence(df)
    n, cols = len(df), comps if col == "Vector" else [col]
    if (n_ok := int(np.all(np.isfinite(df[cols].to_numpy(dtype=np.float64)), axis=1).sum())) < 50:
        st.error(f"Too few valid samples ({n_ok}): structure functions need at least 50. Load a longer interval or a "
                 "higher data rate.")
        return
    max_s = _number(bar, "Largest Lag", _k(f"sf_max_{key}"), 10 * dt, n * dt / 2, n * dt / 5, "s", 140)
    values = np.ascontiguousarray(_on_grid(df, cols)[1])
    with st.spinner("Computing increments at every lag"), \
            _timed("Structure functions"):
        lags, sf = _sf(values, max(2, int(max_s / dt)), 40)
    tau = lags * dt
    unit = df.attrs.get('unit', '')
    orders = [1, 2, 3, 4, 5, 6]
    p_max = max(1, int(np.floor(np.log10(n))) - 1)
    fig = go.Figure()
    for i, p in enumerate(orders):
        fig.add_trace(go.Scatter(x=tau, y=sf[f'S{p}'], mode='lines+markers', name=f"S<sub>{p}</sub>",
                                 line=dict(color=RANGE_COLORS[i % 5] if p != 6 else '#000', width=1.6),
                                 marker=dict(size=4), opacity=1 if p <= p_max else 0.45))
    unit_p = (unit if unit.isalpha() else f"({unit})") + "<sup>p</sup>"
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle=f"S<sub>p</sub>(τ) [{unit_p}]" if unit else "S<sub>p</sub>(τ)",
              logx=True, logy=True, title="Structure functions")
    label = f"{key}, {'all components' if col == 'Vector' else _symbol(df, col)}"
    _show(auto_legend(fig, width=370), "sf", scope=f"{key}/{col}", column=(0, 2), label=label)
    fig = go.Figure()
    if col == "Vector" and sf['K_comp'].shape[1] > 1:
        for j, c in enumerate(cols):
            fig.add_trace(go.Scatter(x=tau, y=sf['K_comp'][:, j], mode='lines', name=_symbol(df, c),
                                     line=dict(color=COMPONENT_COLORS[j % 3], width=1), opacity=0.7))
    fig.add_trace(go.Scatter(x=tau, y=sf['K'], mode='lines+markers', name='K (mean)' if col == "Vector" else 'K',
                             line=dict(color='black', width=2.2), marker=dict(size=5)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Kurtosis K(τ)", logx=True, logy=True,
              title="Scale-dependent kurtosis")
    gaussian_line(fig)
    _show(auto_legend(fig, width=370), "kurtosis", scope=f"{key}/{col}", column=(1, 2), label=label)

    with _details():
        _render_exponents(key, col, tau, sf, orders, p_max, dt, n)


def _render_exponents(key, col, tau, sf, orders, p_max, dt, n):
    """Scaling exponents fitted over a range of lags."""
    import pandas as pd
    import plotly.graph_objects as go
    from physics import scaling_exponents
    from plots import lab_style, auto_legend
    st.markdown("#### Scaling Exponents ζ<sub>p</sub>", unsafe_allow_html=True)
    whole = tau[-1] / tau[0]
    bar = _bar("exponents")
    rng = _lag_range(bar, "Fit", f"sf_fit_{key}_{col}", tau, (tau[0] * whole ** 0.2, tau[0] * whole ** 0.7),
                     help="Lags used for ζ_p. Set them to the inertial range of your interval; the first values are only "
                          "the middle of the plotted lags.")
    ess = bar.checkbox("Extended Self-Similarity", key=_k("sf_ess"),
                       help="Fit S_p against S_3 instead of τ (Benzi et al. 1993); widens the usable range")
    zeta = scaling_exponents(tau, sf, orders, rng, ess=ess)
    pz = np.array(orders, dtype=float)
    zs = np.array([zeta[p][0] for p in orders])
    es = np.array([zeta[p][1] for p in orders])
    if not ess and np.isfinite(zeta[3][0]) and zeta[3][0] != 0:
        zs_n, es_n = zs / zeta[3][0], es / abs(zeta[3][0])
    else:
        zs_n, es_n = zs, es
    g1, g2 = st.columns([3, 2])
    with g1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pz, y=zs_n, mode='markers+lines', name='Measured',
                                 error_y=dict(type='data', array=es_n, visible=True),
                                 line=dict(color='#d62728', width=2), marker=dict(size=8)))
        pp = np.linspace(0, 6.5, 50)
        fig.add_trace(go.Scatter(x=pp, y=pp / 3, mode='lines', name='K41: p/3', line=dict(color='#888', dash='dash')))
        fig.add_trace(go.Scatter(x=pp, y=pp / 9 + 2 * (1 - (2 / 3) ** (pp / 3)), mode='lines', name='She–Lévêque',
                                 line=dict(color='#1f77b4', dash='dot')))
        lab_style(fig, height=380, xtitle="Order p", ytitle="ζ<sub>p</sub> / ζ<sub>3</sub>")
        fig.update_xaxes(range=[0, 6.5])
        _show(auto_legend(fig, width=700), "zeta", scope=f"{key}/{col}", alone=True)
    with g2:
        st.dataframe(pd.DataFrame({'p': orders, 'ζ_p (fit)': [f"{z:.3f} ± {e:.3f}" for z, e in zip(zs, es)],
                                   'ζ_p / ζ_3': [f"{z:.3f}" for z in zs_n], 'K41 p/3': [f"{p / 3:.3f}" for p in orders]}),
                     hide_index=True, width="stretch", height=35 * 7 + 3)
    _notes(f"S_p(τ) = ⟨|δx(τ)|^p⟩ with δx the {'vector increment magnitude' if col == 'Vector' else 'increment'}, "
               f"on a uniform {dt:.3g} s grid that skips data gaps. K(τ) = ⟨δx_i⁴⟩/⟨δx_i²⟩², per component"
               f"{' and averaged' if col == 'Vector' else ''}; Gaussian 3, growth towards small τ is the signature "
               "of intermittency. ζ_p are normalized by ζ_3 to compare with K41 (p/3) and She and Lévêque (1994). "
               f"With {n:,} samples, orders above about p = {p_max} are not converged (Dudok de Wit 2004) and "
               "drawn faded.")


# ============================================================================
# Phase coherence
# ============================================================================

_TRENDS = {'Cubic': 3, 'Linear': 1, 'None': None}
PHASE_MAX_SAMPLES, PHASE_LAGS = 1 << 18, 30


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _phase_coherence(x: np.ndarray, max_lag: int, n_copies: int, order):
    """Index and increment kurtosis of one variable (cached, so adding a variable computes only that one)."""
    from physics import phase_coherence, close_series, structure_functions, log_lags
    lags = log_lags(len(x), max_lag, PHASE_LAGS)
    return lags, phase_coherence(x, lags, n_copies, order), structure_functions(close_series(x, order), lags, (1,))['K']


def render_phase_analysis(datasets: dict, info: dict):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import log_lags, longest_block
    from plots import lab_style, auto_legend, gaussian_line, COMPONENT_COLORS
    lines = _series(datasets)
    if not lines:
        st.info("Needs a time series dataset")
        return
    bar = _bar()
    key = _pick_dataset(bar, list(lines), "phase_dataset")
    df = lines[key]
    order = _variable_order(df)
    cols = bar.pills("Variables", order, selection_mode="multi", default=order, key=_k(f"phase_cols_{key}"),
                     format_func=lambda c: _button_name(df, c))
    cols = [c for c in df.columns if c in cols]
    if not cols:
        st.caption("Pick at least one variable")
        return
    grid_t, grid, dt = _on_grid(df, list(df.columns))
    grid = grid[:, [list(df.columns).index(c) for c in cols]]
    block, i0, i1 = longest_block(grid)
    if len(block) < 256:
        st.error(f"Only {len(block)} samples in a row without a gap: the phases need at least 256. Load a longer "
                 "interval or a higher data rate.")
        return
    if len(block) < 0.98 * len(grid):
        st.warning(f"Phases need data without gaps, so only the longest unbroken stretch is used: "
                   f"{grid_t[i0]:%Y-%m-%d %H:%M:%S} to {grid_t[i1 - 1]:%H:%M:%S}, "
                   f"{100 * len(block) / len(grid):.0f} % of the interval.")
    factor = int(np.ceil(len(block) / PHASE_MAX_SAMPLES))
    if factor > 1:
        block = block[:len(block) // factor * factor].reshape(-1, factor, block.shape[1]).mean(axis=1)
        dt *= factor
    n = len(block)

    max_s = _number(bar, "Largest Lag", _k(f"phase_max_{key}"), 10 * dt, n * dt / 4, n * dt / 10, "s", 140)
    max_lag = max(2, int(max_s / dt))
    tau = log_lags(n, max_lag, PHASE_LAGS) * dt
    rng = _lag_range(bar, "Average", f"phase_mean_{key}", tau, (tau[0], tau[-1]),
                     help="Lags averaged in the table, shaded in the plot. They start with every lag; set them to the "
                          "range you study.")
    with _options(bar):
        trend = st.segmented_control("Remove Trend", list(_TRENDS), default="Cubic", key=_k("phase_trend"), required=True,
                                     help="Polynomial subtracted before the phases are computed. A slow change across "
                                          "the interval is itself a coherent structure and raises the index. Cubic as "
                                          "in Chian and Miranda (2009).")
        copies = st.number_input("Random-Phase Copies", 20, 500, 100, 10, key=_k("phase_copies"),
                                 help="Copies of the signal with the same spectrum and random phases. More copies give "
                                      "a smoother index and take longer.")
    results = {}
    try:
        with st.spinner("Computing the random-phase copies"), \
                _timed("Phase coherence"):
            for j, c in enumerate(cols):
                if np.ptp(block[:, j]) > 0:
                    results[c] = _phase_coherence(np.ascontiguousarray(block[:, j]), max_lag,
                                                  int(copies), _TRENDS[trend])
    except Exception as e:
        st.error(f"Phase coherence failed: {e}")
        return
    if not results:
        st.error("The chosen variables are constant in this interval")
        return
    names, plain = {c: _symbol(df, c) for c in results}, {c: _col_name(c) for c in results}
    comps = _components(df)
    scalar_colors = ['#000000', '#d62728', '#1f77b4', '#2ca02c']
    colors = {c: '#000000' if _is_magnitude(df, c) else COMPONENT_COLORS[comps.index(c) % 3] if c in comps
              else scalar_colors[i % 4] for i, c in enumerate(results)}

    sel = (tau >= rng[0] * 0.98) & (tau <= rng[1] * 1.02)
    coord = _coord_of(df)
    fig = go.Figure()
    fig.add_vrect(x0=rng[0], x1=rng[1], fillcolor="rgba(53,102,214,0.10)", line_width=0, layer='below')
    lo = np.min([r['lo'] for _, r, _ in results.values()], axis=0)
    hi = np.max([r['hi'] for _, r, _ in results.values()], axis=0)
    ok = np.isfinite(lo) & np.isfinite(hi)
    fig.add_trace(go.Scatter(x=np.r_[tau[ok], tau[ok][::-1]], y=np.r_[hi[ok], lo[ok][::-1]], fill='toself',
                             fillcolor='rgba(120,120,120,0.28)', line=dict(width=0), mode='lines',
                             name='Random', hoverinfo='skip'))
    for c, (_, r, _) in results.items():
        fig.add_trace(go.Scatter(x=tau, y=r['C'], mode='lines+markers', name=names[c],
                                 line=dict(color=colors[c], width=1.8), marker=dict(size=4)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Phase coherence index C<sub>φ</sub>", logx=True)
    shown = np.concatenate([r['C'] for _, r, _ in results.values()] + [lo, hi])
    shown = shown[np.isfinite(shown)]
    fig.update_yaxes(range=[min(-0.1, shown.min() - 0.05), max(1.05, shown.max() + 0.05)] if len(shown) else [-0.1, 1.05])
    _show(auto_legend(fig, width=370), "phase", scope=f"{key}/index", column=(0, 2), label=key)
    fig = go.Figure()
    for c, (_, _, k) in results.items():
        fig.add_trace(go.Scatter(x=tau, y=k, mode='lines+markers', name=names[c],
                                 line=dict(color=colors[c], width=1.8), marker=dict(size=4)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Increment kurtosis K(τ)", logx=True, logy=True)
    gaussian_line(fig)
    _show(auto_legend(fig, width=370), "phase_k", scope=f"{key}/kurtosis", column=(1, 2), label=key)

    with _details():
        rows = []
        for c, (_, r, _) in results.items():
            good = sel & np.isfinite(r['C'])
            if not good.any():
                rows.append({'Variable': plain[c], 'Mean C': "not determined", 'Largest C': "–", 'At τ [s]': "–",
                             'Lags Above Random': "–"})
                continue
            best = np.nonzero(good)[0][int(np.argmax(r['C'][good]))]
            rows.append({'Variable': plain[c], 'Mean C': f"{r['C'][good].mean():.3f}",
                         'Largest C': f"{r['C'][best]:.3f} ± {r['err'][best]:.3f}", 'At τ [s]': f"{tau[best]:.3g}",
                         'Lags Above Random': f"{int(np.sum(r['C'][good] > r['hi'][good]))} of {int(good.sum())}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if any(np.isnan(r['C']).any() for _, r, _ in results.values()):
            st.caption("Lags where the index cannot be determined (its uncertainty is above 0.25) are left out: load a "
                       "longer interval to reach them.")
        _notes(
            "C_φ(τ) = (S_PRS − S_ORG)/(S_PRS − S_PCS) with S(τ) = ⟨|x(t + τ) − x(t)|⟩ (Hada et al. 2003; Koga et al. 2007; "
            "Chian and Miranda 2009). ORG is the signal, PRS the mean of copies with the same power spectrum and random "
            "phases, PCS the copy with all phases equal. 0: random phases; 1: fully aligned phases, that is coherent "
            "structures. At the largest τ it can leave this range and says little. Gray: where 95 % of the random-phase "
            "copies fall; ± is their standard deviation. If the kurtosis and C_φ rise together towards small τ, the intermittency comes from coherent structures. Noise has random "
            "phases, so C_φ drops where the instrument noise takes over.")
        st.caption(f"{_dataset_line(key, df, info)}{f', {coord}' if coord else ''}. {n:,} samples analyzed"
                   + (f", averaged in blocks of {factor} to {1 / dt:.4g} samples/s" if factor > 1 else "")
                   + ". Fourier phases assume a periodic signal, and a jump between its ends would count as a coherent "
                     "structure. Whatever trend is chosen, the ends are therefore trimmed by at most 2 % to a common level "
                     "and the line joining them is subtracted. The random phases start from a fixed seed, so a repeat gives the same result.")
        table = {'tau_s': tau}
        for c, (_, r, k) in results.items():
            table.update({f"C_{c}": r['C'], f"C_{c}_random_2.5%": r['lo'], f"C_{c}_random_97.5%": r['hi'], f"K_{c}": k})
        st.download_button("Download Phase Coherence (CSV)", pd.DataFrame(table).to_csv(index=False),
                           "mms_phase_coherence.csv", "text/csv", on_click="ignore", key=f"phase_csv{_suffix()}")


# ============================================================================
# Energy cascade rate (Politano–Pouquet third-order law)
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600)
def _cascade_inputs(probe: str, trange: tuple):
    """FPI ion moments with the FGM field averaged over each FPI sample (all GSE). Burst moments first for
    intervals up to 3 h, fast survey otherwise."""
    import pandas as pd
    from downloader import load_fgm, load_products
    dur = (pd.Timestamp(trange[1]) - pd.Timestamp(trange[0])).total_seconds()
    errors = []
    for rate in (('brst', 'fast') if dur <= 3 * 3600 else ('fast', 'brst')):
        try:
            v, n, t = (load_products(resolve('fpi', probe, rate, 'dis-moms', q, '', 'gse'), list(trange))['DIS']
                       for q in ('Bulk velocity', 'Number density', 'Temperature'))
            if len(v) < 50:
                raise ValueError(f"only {len(v)} samples")
            fgm = load_fgm(list(trange), probe, 'brst' if rate == 'brst' else 'srvy')
        except Exception as e:
            errors.append(f"{_FPI_RATES[rate]}: {e}")
            continue
        return dict(t=v.index.values.astype('datetime64[ns]').astype('int64'), v=v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float),
                    b=_mean_over(v.index, fgm[['Bx', 'By', 'Bz']]),
                    n=n['N'].reindex(v.index, method='nearest').to_numpy(dtype=float),
                    t_i=float(np.nanmedian(_scalar_temperature(t))),
                    source=f"FPI ion {_FPI_RATES[rate]} moments and FGM {'burst' if rate == 'brst' else 'survey'}, field "
                           "averaged over each FPI sample")
    raise ValueError("no FPI ion moments for this interval (" + "; ".join(errors) + ")")


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _cascade(v: np.ndarray, b_a: np.ndarray, dt: float, max_lag: int):
    from physics import cascade_rate, log_lags
    lags = log_lags(len(v), max_lag, 30)
    return lags, cascade_rate(v, b_a, lags, dt)


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _sci(x: float, digits: int = 3) -> str:
    if not np.isfinite(x):
        return "–"
    if x == 0 or 1e-2 <= abs(x) < 10 ** digits:
        return f"{x:.{digits}g}".replace('-', '−')
    m, e = f"{x:.{digits - 1}e}".split('e')
    return f"{m} × 10{str(int(e)).translate(_SUP)}"


def render_cascade_analysis(datasets: dict, info: dict):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import alfven_units, correlation_time, angle_deg, _E, _MP
    from plots import lab_style, auto_legend
    if _server_only(info):
        return
    bar = _bar()
    info = _pick_context(bar, info, "cas_context")
    probe, trange = info['probe'], info['trange']
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('cascade_inputs', {})
    if key not in store:
        st.markdown("<p class='lede'>How fast does turbulence pass energy from large scales to small ones, where it heats "
                    "the plasma? The third-order law of Politano and Pouquet (1998) gives that rate ε from the ion velocity, "
                    f"the density and the magnetic field. This loads the FPI ion moments and FGM data of {_craft(probe)}: "
                    "burst moments (0.15 s) for intervals up to 3 h that have them, else fast survey (4.5 s).</p>",
                    unsafe_allow_html=True)
        if st.button("Compute Cascade Rate", type="primary", key="cascade_go" + _suffix()):
            try:
                with st.spinner("Loading FPI ion moments and FGM"):
                    store[key] = _cascade_inputs(probe, tuple(trange))
                st.rerun()
            except Exception as e:
                st.error(str(e))
        return
    inp = store[key]
    df = pd.DataFrame(np.column_stack([inp['v'], inp['b'], inp['n']]), index=pd.to_datetime(inp['t']),
                      columns=['vx', 'vy', 'vz', 'bx', 'by', 'bz', 'n'])
    _, grid, dt = _on_grid(df, list(df.columns))
    v, bnt, dens = grid[:, :3], grid[:, 3:6], grid[:, 6]
    n0 = float(np.nanmean(dens))
    b_a = alfven_units(bnt, n0)
    nsamp = int(np.isfinite(v[:, 0]).sum())
    dur = nsamp * dt
    max_s = _number(bar, "Largest Lag", _k(f"cas_max_{key}"), 10 * dt, len(v) * dt / 2, len(v) * dt / 4, "s", 140)
    lags, res = _cascade(np.ascontiguousarray(v), np.ascontiguousarray(b_a), dt, max(2, int(max_s / dt)))
    tau = lags * dt
    speed = res['speed']
    b0, b_typical = float(np.linalg.norm(np.nanmean(bnt, axis=0))), float(np.nanmedian(np.linalg.norm(bnt, axis=1)))
    d_i = 227.7 / np.sqrt(n0)
    rho_i = np.sqrt(2 * inp['t_i'] * _E / _MP) / (_E * b_typical * 1e-9 / _MP) / 1e3
    tau_i = max(d_i, rho_i) / speed
    tau_c = correlation_time(bnt, dt)
    ok_rng = np.isfinite(tau_c) and tau_c > tau_i
    first = tuple(np.clip((tau_i, tau_c) if ok_rng else (0, 0), tau[0], tau[-1]))
    if first[1] < 1.3 * first[0]:         # no inertial range among these lags: their middle part
        first = tau[0] * (tau[-1] / tau[0]) ** 0.3, tau[0] * (tau[-1] / tau[0]) ** 0.7
    rng = _lag_range(bar, "Average", f"cas_mean_{key}", tau, first,
                     help="Lags averaged for ε, shaded in the plot. They start with the inertial range, from the ion "
                          "scale to the correlation time.")
    sel = (tau >= rng[0] * 0.995) & (tau <= rng[1] * 1.005) & np.isfinite(res['eps'])

    fig = go.Figure()
    fig.add_vrect(x0=rng[0], x1=rng[1], fillcolor="rgba(53,102,214,0.10)", line_width=0, layer='below')
    for name, k, color, width in (("ε<sup>+</sup>", 'eps_p', '#d62728', 1.2), ("ε<sup>−</sup>", 'eps_m', '#1f77b4', 1.2),
                                  ("ε", 'eps', 'black', 2.0)):
        y = res[k]
        fig.add_trace(go.Scatter(x=tau, y=np.abs(y), mode='lines', name=name, line=dict(color=color, width=width),
                                 opacity=1 if k == 'eps' else 0.7))
        pos = y > 0
        fig.add_trace(go.Scatter(x=tau[pos], y=y[pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5),
                                 error_y=dict(type='data', array=res['err'][pos], visible=True, thickness=1, color='#999')
                                 if k == 'eps' else None))
        fig.add_trace(go.Scatter(x=tau[~pos], y=-y[~pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5, symbol='circle-open',
                                             line=dict(width=1.2))))
    for t_, lbl in ((tau_i, "ion scale"), (tau_c, "τ<sub>c</sub>")):
        if np.isfinite(t_) and tau[0] <= t_ <= tau[-1]:
            fig.add_vline(x=t_, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(t_), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="|ε| [J kg<sup>−1</sup> s<sup>−1</sup>]", logx=True,
              logy=True, title=_interval_title(probe, "Energy Cascade Rate", '', [pd.Timestamp(t) for t in trange]))
    _show(auto_legend(fig, width=900), "cascade", scope=f"{probe}/{trange[0]}", label=_craft(probe))
    with _details():
        eps_sel = res['eps'][sel]
        # The lags of a range are not independent, so their mean is as uncertain as a single one
        error = float(np.nanmedian(res['err'][sel])) if len(eps_sel) else float('nan')
        rho = n0 * 1e6 * _MP
        left, right = st.columns(2, gap="large")
        with left:
            if len(eps_sel):
                m = float(np.mean(eps_sel))
                rows = [("ε, mean over the range", f"{_sci(m)} J kg⁻¹ s⁻¹"),
                        ("Its standard error", f"{_sci(error, 2)} J kg⁻¹ s⁻¹"),
                        ("ε⁺, ε⁻", ", ".join(_sci(float(np.mean(res[k][sel]))) for k in ('eps_p', 'eps_m')) + " J kg⁻¹ s⁻¹"),
                        ("ρε", f"{_sci(m * rho)} W m⁻³"),
                        ("Lags with ε > 0", f"{float(np.mean(eps_sel > 0)) * 100:.0f} % of {int(sel.sum())}")]
            else:
                rows = [("ε", "no lags in the chosen range")]
            rows += [("Mean flow U", f"{speed:.0f} km/s"),
                     ("θ<sub>BV</sub>", f"{angle_deg(np.nanmean(bnt, axis=0), np.nanmean(v, axis=0)):.0f}°"),
                     ("n, |B₀|", f"{n0:.3g} cm⁻³, {b0:.3g} nT"),
                     ("Ion scale, τ<sub>c</sub>", f"{tau_i:.3g} s, {tau_c:.3g} s" if np.isfinite(tau_c) else f"{tau_i:.3g} s, –"),
                     ("Samples", f"{nsamp:,} at {dt:.3g} s")]
            st.markdown(_table_html(rows), unsafe_allow_html=True)
        with right:
            _cascade_checks(eps_sel, error, dur / tau_c if np.isfinite(tau_c) else float('nan'),
                            speed / (21.8 * b_typical / np.sqrt(n0)), float(np.nanstd(dens) / n0))
        _notes(
            f"{inp['source']}, {_period(df)}. ε is the energy that each kilogram of plasma passes from large to small "
            "scales per second, and so an estimate of the heating rate of the turbulence. Elsasser fields z± = v ± b with "
            "b = B/√(μ₀ρ) at the mean density, Taylor's "
            "hypothesis along the mean flow U: ε± = 3⟨δz∓_U |δz±|²⟩/(4Uτ), with δz_U the component along U, and "
            "ε = (ε⁺ + ε⁻)/2 (Politano and Pouquet 1998; Sorriso-Valvo et al. 2007). Filled markers: ε > 0, a direct cascade; open markers: ε < 0. The shaded "
            "band is the averaged range; by default it runs from the Taylor-shifted ion scale (larger of ρ_i and d_i, "
            "dotted line) to the correlation time of B. Error bars are standard errors that count one independent sample "
            "per lag length. The law assumes homogeneous, isotropic, incompressible "
            "turbulence. Hadid et al. (2018) found with Cluster and THEMIS that ρε is about 10⁻¹³ W m⁻³ in the "
            "magnetosheath, some two orders of magnitude or more above the fast solar wind (about 10⁻¹⁶), and "
            "that density fluctuations, which this law leaves out, raise the rate.")


def _cascade_checks(eps, error: float, n_corr: float, mach: float, compress: float):
    """Whether the interval meets the assumptions of the third-order law."""
    same = float(max(np.mean(eps > 0), np.mean(eps < 0))) if len(eps) else float('nan')
    clear = abs(float(np.mean(eps))) / error if len(eps) and error > 0 else float('nan')
    checks = [("Clear of zero, |ε| ≥ 2 standard errors", f"{clear:.2g}", clear >= 2),
              ("One sign over the range", f"{100 * same:.0f} % of the lags", same >= 0.9),
              ("Enough samples, T/τ<sub>c</sub> ≥ 10", f"{n_corr:.0f}", n_corr >= 10),
              ("Taylor's hypothesis, V/V<sub>A</sub> ≥ 2", f"{mach:.2g}", mach >= 2),
              ("Nearly incompressible, δn/n ≤ 0.2", f"{compress:.2g}", compress <= 0.2)]
    word = {True: "<td class='word yes'>Yes</td>", False: "<td class='word no'>No</td>"}
    rows = "".join(f"<tr><td>{name}</td><td>{value}</td>{word[bool(ok)]}</tr>" for name, value, ok in checks)
    st.markdown("<table class='lab-place lab-checks'><tr><th>Does the law apply here?</th><th>Value</th><th>Met</th></tr>"
                f"{rows}</table>", unsafe_allow_html=True)
    failed = sum(not ok for *_, ok in checks)
    st.caption("ε cannot be told from zero in this interval. Third-order moments converge slowly: a longer interval, or the "
               "mean over many intervals, is needed." if not clear >= 2 else
               "All conditions are met: ε can be compared with published rates." if not failed else
               "One condition is not met: treat ε as an order of magnitude." if failed == 1 else
               f"{failed} of {len(checks)} conditions are not met: do not use ε as a heating rate for this interval.")


# ============================================================================
# Partial variance of increments
# ============================================================================

def render_pvi_analysis(datasets: dict, info: dict):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import pvi_series, pvi_events, structure_functions
    from plots import lab_style
    vec = {k: v for k, v in _lines(datasets).items() if len(_components(v)) == 3 and not _is_position(v)}
    if not vec:
        st.info("PVI needs a vector dataset (three components)")
        return
    keys = sorted(vec, key=lambda k: (vec[k].attrs.get('label') != 'B', k))
    bar = _bar()
    key = _pick_dataset(bar, keys, "pvi_dataset")
    df = vec[key]
    dt = _cadence(df)
    comps = _components(df)
    max_lag = max(2, len(df) // 10)
    _clamp_state(_k("pvi_lag"), 1, max_lag)
    lag = figure_settings.with_limits(bar, f"1 to {max_lag} samples of {dt:.3g} s", _k("pvi_lag"), 150).number_input(
        "Lag τ [samples]", 1, max_lag, 1, key=_k("pvi_lag"))
    threshold = figure_settings.with_limits(bar, "0.5 to 20", _k("pvi_theta"), 140).number_input(
        "Threshold θ", 0.5, 20.0, 3.0, 0.5, key=_k("pvi_theta"))
    avg = bar.segmented_control("Average Over", ["Whole Interval", "Moving Window"], default="Whole Interval",
                                key=_k("pvi_avg"), required=True)
    window = None
    if avg == "Moving Window":
        if len(df) < 50:
            st.error(f"Too few samples ({len(df)}): a moving window needs at least 50. Choose Whole Interval or load a "
                     "longer interval.")
            return
        win_s = _number(bar, "Window", _k("pvi_win"), 50 * dt, max(50 * dt, len(df) * dt),
                        max(50 * dt, len(df) * dt / 10), "s", 130, help="Should span many correlation times (Greco et al. 2018)")
        window = int(win_s / dt)
    grid_t, vals, dt = _on_grid(df, comps)
    with _timed("PVI"):
        pvi, rms = pvi_series(vals, int(lag), window)
    if not len(pvi):
        st.error("Not enough data for this lag")
        return
    t_mid = grid_t[:-lag] + pd.Timedelta(seconds=lag * dt / 2)
    events, n_events = pvi_events(pvi, t_mid.values, threshold, dt)
    unit = df.attrs.get('unit', '')
    label = df.attrs.get('label', 'B')
    plot = _subsample_df(pd.DataFrame({'pvi': pvi}, index=t_mid), DRAWN_POINTS)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=plot.index, y=plot['pvi'].to_numpy(), mode='lines', name='PVI',
                               line=dict(color='black', width=1.1), hovertemplate='PVI %{y:.2f}<extra></extra>'))
    for th, c in ((threshold, '#d62728'),) + (((6.0, '#ff7f0e'),) if threshold < 6 else ()):
        fig.add_hline(y=th, line=dict(color=c, dash='dash', width=1.2), annotation_text=f"{th:g}",
                      annotation_position="top left", annotation_font=dict(color=c))
    lab_style(fig, height=430, xtitle="Epoch [UTC]", ytitle=f"PVI ({label}, τ = {lag * dt:.3g} s)",
              title=_interval_title(df.attrs.get('probe'), f"PVI of {_source(key, df)}", _coord_of(df), _span(df)))
    fig.update_layout(showlegend=False, hovermode='x')
    _show(fig, "pvi", scope=key)
    with _details():
        flat = structure_functions(vals, np.array([int(lag)]), orders=(2,))['K'][0]
        c1, c2 = st.columns(2, gap="large")
        c1.markdown(_table_html([
            ("Maximum PVI", f"{np.nanmax(pvi):.2f}"), (f"Events above θ = {threshold:g}", f"{n_events:,}"),
            (f"Time above θ = {threshold:g}", f"{100 * np.mean(pvi[np.isfinite(pvi)] > threshold):.2f} %"),
            ("Increment flatness K(τ)", f"{flat:.2f}"), ("RMS increment", f"{rms:.3g} {unit}"),
            ("Lag τ", f"{lag} sample{'s' if lag != 1 else ''}, {lag * dt:.4g} s")]), unsafe_allow_html=True)
        c2.caption("An event is a run of consecutive samples above the threshold. For Gaussian vector increments PVI² "
                   "follows χ²₃/3, so PVI > 3 would occur in only about 0.0006 % of samples. K(τ) = ⟨ΔB_i⁴⟩/⟨ΔB_i²⟩², "
                   f"averaged over the components, is 3 for Gaussian increments. {_dataset_line(key, df, info)}")
        if events:
            st.markdown("#### Strongest Events")
            st.dataframe(pd.DataFrame({
                'Peak time (UTC)': pd.to_datetime([e['time'] for e in events]).strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3],
                'Peak PVI': [f"{e['peak']:.2f}" for e in events],
                'Duration above θ [s]': [f"{e['duration']:.3g}" for e in events]}),
                hide_index=True, width="stretch", height=min(36 * (len(events) + 1) + 4, 330))
        with st.expander("Definition", type="compact", key=f"quiet_pvi{_suffix()}"):
            st.markdown(r"""
For a vector field $\mathbf{B}$ sampled at times $t$, with lag $\tau$ (Greco et al. 2008, 2018):

$$\mathrm{PVI}(t,\tau) = \frac{|\Delta\mathbf{B}(t,\tau)|}{\sqrt{\langle|\Delta\mathbf{B}(t,\tau)|^2\rangle}}, \qquad \Delta\mathbf{B}(t,\tau) = \mathbf{B}(t+\tau) - \mathbf{B}(t)$$

The angle brackets average over the whole interval or over a moving window. PVI > 3 marks non-Gaussian structures,
PVI > 6 is typical of current sheets and reconnection sites (Servidio et al. 2011). Each value is placed at the
center of its increment.
""")


# ============================================================================
# Event overview
# ============================================================================

_OVERVIEW_PANELS = ["Magnetic Field B", "Electric Field E", "Density", "Ion Velocity", "Electron Velocity",
                    "Temperature", "Ion Spectrogram", "Electron Spectrogram"]
_OVERVIEW_DEFAULT = ["Magnetic Field B", "Density", "Ion Velocity", "Ion Spectrogram", "Electron Spectrogram"]


def _server_only(info) -> bool:
    """True (after a note) when the loaded data came from an uploaded file."""
    if not info.get('contexts'):
        st.info("This page needs MMS data loaded from the SDC, not an uploaded file.")
    return not info.get('contexts')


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
            return (value, failed) if any(_has_values(d) for d in value.values()) else (None, ["no valid values in this interval"])
        except Exception as e:
            return None, [str(e)]
    new = [name for name in panels if name not in store]
    store.update(zip(new, in_parallel(load, new)))
    out, errors = {}, []
    for name in panels:
        value, failed = store[name]
        if value is not None:
            out[name] = value
        errors += [f"{name}: {e}" for e in failed]
    return out, errors


def _retry_overview():
    for store in st.session_state.get('overview_cache', {}).values():
        for name in [n for n, (_, failed) in store.items() if failed]:
            del store[name]


def render_overview(datasets: dict, info: dict):
    import pandas as pd
    from plots import plot_stack, symbol, COMPONENT_COLORS
    if _server_only(info):
        return
    loaded = [p for p, _ in info['contexts']]
    trange = info['contexts'][0][1]
    minutes = (pd.Timestamp(trange[1]) - pd.Timestamp(trange[0])).total_seconds() / 60
    bar = _bar()
    first = loaded[_POSITION] if _POSITION < len(loaded) else "1234"[(int(loaded[0]) - 1 + _POSITION) % 4]
    probe = bar.selectbox("Spacecraft", ["1", "2", "3", "4"], index="1234".index(first), key=_k("ov_probe"),
                          format_func=_craft, help="Any spacecraft, also one that is not loaded", width=130)
    res = bar.segmented_control("Resolution", ["Survey", "Burst"], default="Burst" if minutes <= 15 else "Survey",
                                key=_k("ov_res"), required=True,
                                help="Burst: FGM 128/s, EDP 8192/s, FPI 0.15 s (ions) and 0.03 s (electrons), only in burst "
                                     "intervals. Survey: FGM 16/s, EDP 32/s, FPI 4.5 s.")
    panels = bar.pills("Panels", _OVERVIEW_PANELS, selection_mode="multi", default=_OVERVIEW_DEFAULT, key=_k("ov_panels"))
    if not panels:
        st.caption("Pick at least one panel")
        return
    burst = res == "Burst"
    if minutes > 120 and burst:
        st.warning("Burst data over more than two hours means many large files; Survey is faster.")
    with st.spinner("Loading the overview panels"), _timed("Overview"):
        data, errors = _overview_data(probe, burst, tuple(trange), tuple(p for p in _OVERVIEW_PANELS if p in panels))
    budget, out = max(3000, DRAWN_POINTS // 4), []
    for name, d in data.items():
        species, df = next(iter(d.items()))
        if name in ("Density", "Temperature"):
            traces = []
            for s, frame in d.items():
                col = 'N' if name == "Density" else 'T'
                sub = _subsample_df(frame[['N']] if col == 'N' else _scalar_temperature(frame).to_frame('T'), budget)
                traces.append((symbol(col, s), sub.index, sub[col].to_numpy(), '#000000' if s == 'i' else '#d62728'))
            out.append({'kind': 'lines', 'traces': traces, 'log': True,
                        'ytitle': "n<br>[cm⁻³]" if name == "Density" else "T<br>[eV]"})
        elif name.endswith("Spectrogram"):
            out.append(_spectrogram_panel(name.split()[0], df))
        else:
            cols = _components_of(df) + (['Bt'] if 'Bt' in df else [])
            sub = _subsample_df(df[cols], budget)
            letter = cols[0][0]
            out.append({'kind': 'lines', 'traces': [(symbol(c, species), sub.index, sub[c].to_numpy(), color)
                                                    for c, color in zip(cols, COMPONENT_COLORS)],
                        'ytitle': f"{letter}{f'<sub>{species}</sub>' if species else ''} GSE<br>"
                                  f"[{ {'B': 'nT', 'E': 'mV/m', 'V': 'km/s'}[letter]}]"})
    for e in errors:
        st.warning(f"Not loaded: {e}")
    if errors:
        st.button("Try Again", key="ov_again" + _suffix(), on_click=_retry_overview, help="Load the missing panels once more")
    if not out:
        return
    index = next(iter(next(iter(data.values())).values())).index
    _show(plot_stack(out, title=_interval_title(probe, "Overview", '', _span(pd.DataFrame(index=index), trange))),
          "event_overview", scope="/".join([probe, trange[0], res, *data]), label=f"{_craft(probe)}, {res.lower()}")
    with _details():
        _notes(f"{_craft(probe)}, FGM {'burst' if burst else 'survey'}, EDP and FPI {'burst' if burst else 'fast survey'} data: "
               "moments and omnidirectional energy spectra (differential energy flux, keV/(cm² s sr keV)), GSE. T = (T∥ + "
               "2T⊥)/3. Panels share the time axis. These products are loaded for the overview only; load them from the data "
               "form to analyze them.")


def _components_of(df) -> list:
    return [c for c in df.columns if len(c) == 2 and c[1] in 'xyz']


# ============================================================================
# Location and solar wind
# ============================================================================

ORBIT_PAD_H = 16  # hours of orbit shown either side of the interval


def _positions(trange: tuple, probe: str) -> list:
    """MEC positions of one spacecraft around the interval, in R_E: [GSE, GSM]."""
    import pandas as pd
    from downloader import in_parallel, load_product
    hours = pd.Timedelta(hours=ORBIT_PAD_H)
    wide = [(pd.Timestamp(trange[0]) - hours).strftime(_FMT), (pd.Timestamp(trange[1]) + hours).strftime(_FMT)]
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
        lambda: load_omni((t0 - pad).to_pydatetime(), (t1 + pad).to_pydatetime()), lambda: _quiet(_positions, trange, probe)))
    return omni, *(positions or _positions(trange, probe))


def _upstream_at(omni, index):
    """OMNI interpolated to the given times; short gaps (up to 10 min) are bridged."""
    if omni.empty:
        return omni.reindex(index)
    o = omni.interpolate(method='time', limit=10, limit_area='inside')
    return o.reindex(o.index.union(index)).interpolate(method='time', limit_area='inside').reindex(index)


_REGION_COLORS = {'Solar wind': '#e6a100', 'Magnetosheath': '#2e8b57', 'Magnetosphere': '#3566d6',
                  'Unknown': '#888888'}


def _region_result(probe, trange):
    import pandas as pd
    from physics import classify_region, FAIRFIELD_BS_NOSE
    omni, gse, gsm = _context_inputs(probe, tuple(trange))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    sel = (gse.index >= t0 - pd.Timedelta(seconds=45)) & (gse.index <= t1 + pd.Timedelta(seconds=45))
    g, m = gse[sel], gsm.reindex(gse.index[sel], method='nearest', tolerance=pd.Timedelta(seconds=20))
    if g.empty:
        raise ValueError("no MEC positions in this interval")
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


def _pd_mode(values) -> str:
    vals, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return str(vals[np.argmax(counts)]) if len(vals) else ''


def region_label(probe: str, trange: tuple) -> str:
    """Short region label of the loaded interval if computed already this session, else ''."""
    res = st.session_state.get('region_cache', {}).get((probe, tuple(trange)))
    if not res:
        return ''
    near = _pd_mode(res['near'])
    return _pd_mode(res['region']) + (f", near the {near}" if near else '')


@st.cache_resource(show_spinner=False)
def _earth_image() -> str:
    """assets/earth.png mirrored so the day side faces left (+X on a reversed axis), as a data URI."""
    import base64
    import io
    from pathlib import Path
    from PIL import Image, ImageOps
    path = Path(__file__).parent / 'assets' / 'earth.png'
    if not path.exists():
        return ''
    im = ImageOps.mirror(Image.open(path).convert('RGBA')).resize((160, 160), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _omni_rows(up):
    """Medians of the upstream solar wind: [(name, value, unit)]."""
    med = up.median(numeric_only=True)

    def f(key, fmt):
        v = med.get(key, np.nan)
        return format(v, fmt).replace('-', '−') if np.isfinite(v) else "–"
    nose = float(np.sqrt(sum(med.get(c, np.nan) ** 2 for c in ('BSN_x', 'BSN_y', 'BSN_z'))))
    cone = np.degrees(np.arccos(np.clip(abs(med.get('Bx', np.nan)) / med.get('B', np.nan), 0, 1)))
    return [("Field |B|", f('B', '.1f'), "nT"), ("B<sub>y</sub> GSM", f('By_GSM', '.1f'), "nT"),
            ("B<sub>z</sub> GSM", f('Bz_GSM', '.1f'), "nT"),
            ("Cone angle", f"{cone:.0f}" if np.isfinite(cone) else "–", "°"), ("Speed", f('V', '.0f'), "km/s"),
            ("Density", f('n', '.1f'), "cm⁻³"), ("Dynamic pressure", f('Pdyn', '.2f'), "nPa"),
            ("Proton β", f('beta', '.2g'), ""), ("Alfvén Mach number", f('M_A', '.1f'), ""),
            ("Magnetosonic Mach number", f('M_ms', '.1f'), ""), ("SYM-H", f('SYM_H', '.0f'), "nT"),
            ("Bow shock nose", f"{nose:.1f}" if np.isfinite(nose) else "–", "R<sub>E</sub>")]


_PLACE_VIEWS = ["Location", "Upstream Solar Wind", "Model Magnetic Field"]


def render_context_page(datasets: dict, info: dict):
    """Where the spacecraft were, the solar wind upstream of the Earth, and the measured field against a model.
    One view at a time; all loaded spacecraft are shown together."""
    _head(PAGE_TITLES['render_context_page'])
    if _server_only(info):
        return
    trange = info['contexts'][0][1]
    bar = _bar()
    view = bar.segmented_control("View", _PLACE_VIEWS, default=_PLACE_VIEWS[0], key=_k("ctx_view"), required=True)
    cache, fresh, results = st.session_state.setdefault('region_cache', {}), False, {}
    if len(new := [p for p, _ in info['contexts'] if (p, trange) not in cache]) > 1:
        from downloader import in_parallel
        with st.spinner("Loading the positions of the spacecraft"):      # together; below they come from the cache
            in_parallel(lambda p: _quiet(_positions, trange, p), new)
    for p, _ in info['contexts']:
        if (p, trange) not in cache:
            try:
                with st.spinner(f"Loading OMNI solar wind and the position of {_craft(p)}"):
                    cache[(p, trange)] = _region_result(p, trange)
                fresh = True
            except Exception as e:
                st.warning(f"{_craft(p)}: {e}")
                continue
        results[p] = cache[(p, trange)]
    if not results:
        return
    if fresh:
        st.rerun()  # the sidebar was drawn before this page: redraw it with the region
    if next(iter(results.values()))['nominal']:
        st.warning("OMNI has no solar wind data for this interval yet (it is published one to two months behind). "
                   "The region uses average conditions, P_dyn 2 nPa and B_z 0, so treat it as a rough guide; the "
                   "model field is not computed.")
        if view != "Location":
            return
    if view == "Location":
        plane = bar.segmented_control("Plane", ["X–Y", "X–Z"], default="X–Y", key=_k("ctx_plane"), required=True)
        _render_location(results, trange, plane, datasets)
    elif view == "Upstream Solar Wind":
        _render_omni(next(iter(results.values())), trange)
    else:
        probe = next(iter(results))
        if len(results) > 1:
            probe = bar.segmented_control("Spacecraft", list(results), default=probe, key=_k("ctx_probe"),
                                          format_func=_craft, required=True)
        _render_t96({k: df for k, df in datasets.items() if df.attrs.get('probe') == probe}, results[probe], probe, trange)


def _field_ratio(datasets: dict, probe: str, res) -> float:
    """|B| measured by FGM over that of the solar wind: about 1 in the solar wind, 2 to 4 in the magnetosheath."""
    b_sw = float(np.nanmedian(res['up']['B'])) if 'B' in res['up'] and res['up']['B'].notna().any() else np.nan
    b = next((float(np.nanmedian(df['Bt'])) for df in datasets.values()
              if df.attrs.get('instrument') == 'FGM' and df.attrs.get('probe') == probe), np.nan)
    return b / b_sw


def _location_table(results: dict, datasets: dict) -> str:
    """One column per spacecraft."""
    columns = {}
    for p, res in results.items():
        pos = res['gse'].reindex(res['times']).to_numpy()
        g = res['gsm'].reindex(res['times'])
        mlt = (12 + np.degrees(np.arctan2(np.nanmedian(g['Y']), np.nanmedian(g['X']))) / 15) % 24
        names, counts = np.unique(res['region'].astype(str), return_counts=True)
        region = names[np.argmax(counts)]
        if len(names) > 1:
            region += f"<br><small>{100 * counts.max() / counts.sum():.0f} % of the time</small>"
        if near := _pd_mode(res['near']):
            region += f"<br><small>near the {near}</small>"
        d_mp, d_bs = float(np.nanmedian(res['d_mp'])), float(np.nanmedian(res['d_bs']))
        num = lambda v: f"{v:.1f}".replace('-', '−') if np.isfinite(v) else "–"
        columns[p] = [region] + [num(np.nanmedian(pos[:, i])) for i in range(3)] + [
            num(float(np.nanmedian(res['r']))), num(mlt), num(d_mp), num(d_bs), num(_field_ratio(datasets, p, res))]
    r_e = "<small>R<sub>E</sub></small>"
    rows = ["Region", f"X GSE {r_e}", f"Y GSE {r_e}", f"Z GSE {r_e}", f"Distance to Earth {r_e}",
            "Local time <small>h MLT</small>", f"To the magnetopause {r_e}", f"To the bow shock {r_e}", "|B| / |B<sub>IMF</sub>|"]
    if all(c[-1] == "–" for c in columns.values()):      # no FGM data loaded
        rows.pop()
    head = "".join(f"<th>{_craft(p)}</th>" for p in columns)
    body = "".join(f"<tr><td>{name}</td>" + "".join(f"<td{' class=word' if i == 0 else ''}>{c[i]}</td>" for c in columns.values())
                   + "</tr>" for i, name in enumerate(rows))
    return f"<table class='lab-place'><tr><th></th>{head}</tr>{body}</table>"


def _render_location(results: dict, trange: tuple, plane: str, datasets: dict):
    """Orbits against the model boundaries, square, with the positions beside them."""
    import pandas as pd
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend, PROBE_COLORS
    from physics import shue_magnetopause, fairfield_bow_shock
    first = next(iter(results.values()))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    pdyn, bz = (float(np.nanmedian(first['up'][c])) for c in ('Pdyn', 'Bz_GSM'))
    nose = float(np.nanmedian(first['nose']))
    left, right = st.columns([5, 4], gap="large")
    c = plane[-1]
    phi = np.linspace(-np.radians(150), np.radians(150), 600)
    fig = go.Figure()
    for r, name, color in ((shue_magnetopause(np.abs(phi), pdyn, bz), "Magnetopause", 'Magnetosphere'),
                           (fairfield_bow_shock(phi, nose), "Bow shock", 'Solar wind')):
        fig.add_trace(go.Scatter(x=r * np.cos(phi), y=r * np.sin(phi), mode='lines', name=name,
                                 line=dict(color=_REGION_COLORS[color], width=1.8)))
    many = len(results) > 1
    far = []
    for p, res in results.items():
        track = res['gse']
        color = PROBE_COLORS[p] if many else '#d62728'
        now = track[(track.index >= t0) & (track.index <= t1)]
        now = now if len(now) else track.reindex(res['times'])
        fig.add_trace(go.Scatter(x=track['X'], y=track[c], mode='lines', name=f"{_craft(p)}, ±{ORBIT_PAD_H} h",
                                 line=dict(color=color, width=1), opacity=0.7, showlegend=False))
        fig.add_trace(go.Scatter(x=now['X'], y=now[c], mode='lines', name=_craft(p), line=dict(color=color, width=4)))
        mid = now.iloc[[len(now) // 2]]
        fig.add_trace(go.Scatter(x=mid['X'], y=mid[c], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(size=9, color=color, line=dict(color='white', width=1.5))))
        far.append(track[['X', c]].agg(['min', 'max']))
    if earth := _earth_image():
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2, xanchor='center',
                             yanchor='middle', sizing='stretch', layer='above')
    x_hi = max([nose + 4] + [float(b.loc['max', 'X']) + 3 for b in far])
    x_lo = min([-20.0] + [float(b.loc['min', 'X']) - 3 for b in far])
    y_max = max([20.0] + [float(b[c].abs().max()) + 3 for b in far])
    side = max(x_hi - x_lo, 2 * y_max)               # a square with equal scales on both axes
    lab_style(fig, height=580, xtitle="X GSE [R<sub>E</sub>]", ytitle=f"{c} GSE [R<sub>E</sub>]",
              title=f"{_crafts(results)} | {_interval_title('', '', '', [t0, t1])}")
    fig.update_xaxes(range=[x_hi, x_hi - side], scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-side / 2, side / 2], constrain='domain')
    fig.update_layout(width=570, margin=dict(l=70, r=20, t=50, b=56), title_font_size=16)
    with left:
        _show(auto_legend(fig, width=570), "orbit", scope=f"{trange[0]}/{plane}")
    with right:
        st.markdown(_location_table(results, datasets), unsafe_allow_html=True)
        st.caption("Medians over the interval. Distances to the boundaries are the shortest ones; positive is outside "
                   "the magnetopause and upstream of the bow shock. |B| / |B_IMF| is about 1 in the solar wind and 2 to 4 in the "
                   "magnetosheath.")
        if len(first['times']) > 2:
            figd = go.Figure()
            for p, res in results.items():
                for col, name, color, dash in (('d_mp', "To the magnetopause", 'Magnetosphere', 'solid'),
                                               ('d_bs', "To the bow shock", 'Solar wind', 'dash' if many else 'solid')):
                    if np.isfinite(res[col]).any():
                        figd.add_trace(go.Scatter(
                            x=res['times'], y=res[col], mode='lines', name=name, showlegend=not many,
                            line=dict(color=PROBE_COLORS[p] if many else _REGION_COLORS[color], dash=dash, width=1.8),
                            hovertemplate=f"{_craft(p)}: %{{y:.1f}} R<sub>E</sub><extra></extra>"))
            if many:            # the colors are those of the orbits; the legend tells the two boundaries apart
                for name, dash in (("To the magnetopause", 'solid'), ("To the bow shock", 'dash')):
                    figd.add_trace(go.Scatter(x=first['times'][:1], y=[None], mode='lines', name=name,
                                              line=dict(color='black', dash=dash, width=1.8)))
            figd.add_hline(y=0, line=dict(color='black', width=1))
            lab_style(figd, height=290, xtitle="Epoch [UTC]", ytitle="Distance [R<sub>E</sub>]")
            figd.update_layout(margin=dict(t=36), legend=dict(orientation='h', x=1, y=1.01, xanchor='right', yanchor='bottom',
                                                              font=dict(size=12)))
            _show(figd, "boundary_distance", scope=trange[0])
    _notes(f"The region follows from the model boundaries for the upstream solar wind, P_dyn {pdyn:.2f} nPa and B_z "
           f"{bz:.1f} nT (GSM): the Shue et al. (1998) magnetopause, and the Fairfield (1971) average bow shock scaled so "
           "that its nose matches the OMNI bow shock nose (Farris and Russell 1994 standoff distance). Both are "
           "rotationally symmetric about the X axis and drawn in the plane through the Earth, so a spacecraft far from that "
           "plane can look closer to a boundary than it is; the distances are computed in three dimensions. Near means "
           "within the scatter of the model, about 1 R_E for the magnetopause and 1.5 R_E for the bow shock: "
           "near a boundary, check the region in the data. The thick part of an "
           f"orbit is the loaded interval, the thin line {ORBIT_PAD_H} h before and after it.")


def _render_omni(res, trange):
    """The solar wind around the interval, with its medians beside it."""
    import pandas as pd
    from plots import plot_stack
    o = res['omni']
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    panels = [("B [nT]", [('B', '|B|', 'black'), ('By_GSM', 'B<sub>y</sub> GSM', '#2ca02c'),
                          ('Bz_GSM', 'B<sub>z</sub> GSM', '#d62728')]),
              ("V [km/s]", [('V', 'V', 'black')]),
              ("n [cm⁻³]", [('n', 'n', 'black')]),
              ("P<sub>dyn</sub> [nPa]", [('Pdyn', 'P<sub>dyn</sub>', 'black')]),
              ("Mach", [('M_A', 'M<sub>A</sub>', 'black'), ('M_ms', 'M<sub>ms</sub>', '#d62728')]),
              ("SYM-H [nT]", [('SYM_H', 'SYM-H', 'black')])]
    fig = plot_stack([dict(kind='lines', ytitle=ytitle, traces=[(name, o.index, o[col].to_numpy(), color)
                                                                for col, name, color in series if col in o])
                      for ytitle, series in panels], title=f"Upstream solar wind, {t0:%d %B %Y}", panel_height=98)
    for i in range(len(panels)):
        fig.add_vrect(x0=t0, x1=t1, fillcolor='#3566d6', opacity=0.18, line_width=0, row=i + 1, col=1)
        fig.update_yaxes(nticks=4, row=i + 1, col=1)
    left, right = st.columns([5, 2], gap="large")
    with left:
        _show(fig, "solar_wind_omni", scope=trange[0])
    with right:
        rows = "".join(f"<tr><td>{a}</td><td>{b} <span>{u}</span></td></tr>" for a, b, u in _omni_rows(res['up']))
        st.markdown(f"<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Medians over the interval</td></tr>"
                    f"{rows}</table>", unsafe_allow_html=True)
    _notes("1-min OMNI data, time-shifted to the bow shock nose (King and Papitashvili 2005). The shaded band is the "
           "loaded interval. The cone angle is between the IMF and the Sun-Earth line; below about 45° the subsolar "
           "shock is quasi-parallel and a foreshock forms upstream of it.")


def _render_t96(datasets, res, probe, trange):
    """The measured field against IGRF and Tsyganenko T96 at the position of the spacecraft."""
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plots import lab_style
    from physics import T96_VALID
    times = res['times']
    if len(times) > 400:
        times = times[np.linspace(0, len(times) - 1, 400).astype(int)]
    gsm = res['gsm'].reindex(times, method='nearest', tolerance=pd.Timedelta(seconds=20)).to_numpy()
    upt = res['up'].reindex(times)
    try:
        model = _t96_cached(times.values, gsm, upt['Pdyn'].to_numpy(), upt['SYM_H'].to_numpy(),
                            upt['By_GSM'].to_numpy(), upt['Bz_GSM'].to_numpy())
    except ImportError:
        st.info("The geopack package is not installed, so the model field is not available.")
        return
    reg = _pd_mode(res['region'])
    if reg != 'Magnetosphere':
        st.info(f"{_craft(probe)} is in the {reg.lower()}. T96 describes the field inside the magnetopause only, so "
                "this comparison is not meaningful here.")
    med = upt.median(numeric_only=True)
    labels = {'Pdyn': 'P_dyn', 'SYM_H': 'SYM-H', 'By_GSM': 'B_y', 'Bz_GSM': 'B_z'}
    out = [f"{labels[k]} {med[k]:.3g} (fitted {lo:g} to {hi:g})" for k, (lo, hi) in T96_VALID.items()
           if np.isfinite(med.get(k, np.nan)) and not (lo <= med[k] <= hi)]
    if out:
        st.warning("Upstream conditions outside the T96 fitting range: " + "; ".join(out) + ".")
    fields = sorted((df for df in datasets.values() if df.attrs.get('instrument') == 'FGM'),
                    key=lambda df: df.attrs.get('coord') not in ('GSE', 'GSM'))
    fgm = fields[0] if fields else None
    coord = (fgm.attrs.get('coord') or '').lower() if fgm is not None else 'gsm'
    if coord not in ('gse', 'gsm'):
        st.info(f"FGM is loaded in {coord.upper()}; load it in GSE or GSM to compare with the model.")
        coord, fgm = 'gsm', None
    b_mod = model[coord]
    obs = None
    if fgm is not None:
        o = fgm[['Bx', 'By', 'Bz']].resample('30s').mean()
        obs = o.reindex(o.index.union(times)).interpolate(method='time', limit_area='inside').reindex(times).to_numpy()
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.015)
    for i, name in enumerate(('B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|')):
        size = lambda a: a[:, i] if i < 3 else np.linalg.norm(a, axis=1)
        if obs is not None:
            fig.add_trace(go.Scatter(x=times, y=size(obs), mode='lines', name='FGM, 30 s means', showlegend=i == 0,
                                     line=dict(color='black', width=1.5), legendgroup='obs'), row=i + 1, col=1)
        fig.add_trace(go.Scatter(x=times, y=size(b_mod), mode='lines', name='IGRF + T96', showlegend=i == 0,
                                 line=dict(color='#d62728', width=1.5, dash='dash'), legendgroup='mod'), row=i + 1, col=1)
        fig.update_yaxes(title_text=f"{name} [nT]", row=i + 1, col=1)
    lab_style(fig, height=600, title=_interval_title(probe, '', coord.upper(), [pd.Timestamp(t) for t in trange]))
    for i, name in enumerate(('B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|')):
        fig.update_yaxes(title_text=f"{name} [nT]", title_font=dict(size=13), tickfont_size=11, nticks=5, row=i + 1, col=1)
    fig.update_layout(legend=dict(orientation='h', y=1.005, x=1, xanchor='right', yanchor='bottom'), margin=dict(t=56),
                      title_font_size=16)
    fig.update_xaxes(title_text="Epoch [UTC]", row=4, col=1)
    left, right = st.columns([5, 2], gap="large")
    with left:
        _show(fig, "field_model_t96", scope=f"{probe}/{trange[0]}")
    with right:
        if obs is not None:
            d = obs - b_mod
            num = lambda v: f"{np.nanmedian(v):.1f}".replace('-', '−')
            rows = [(f"ΔB<sub>{c}</sub>", num(d[:, i]), "nT") for i, c in enumerate('xyz')]
            rows += [("|ΔB|", num(np.linalg.norm(d, axis=1)), "nT"), ("Dipole tilt", num(model['tilt']), "°")]
            st.markdown("<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Median, measured minus model</td>"
                        "</tr>" + "".join(f"<tr><td>{a}</td><td>{b} <span>{u}</span></td></tr>" for a, b, u in rows)
                        + "</table>", unsafe_allow_html=True)
        else:
            st.caption(f"Load FGM of {_craft(probe)} to compare the model with the measured field.")
    _notes("IGRF internal field plus the T96 external field (Tsyganenko 1995; Tsyganenko and Stern 1996), driven "
           "by the OMNI dynamic pressure, B_y and B_z (GSM) and SYM-H in place of Dst, computed with the geopack "
           "package at the MEC positions (30 s).")


@st.cache_data(show_spinner="Computing the T96 model field", ttl=3600, max_entries=8)
def _t96_cached(times, gsm, pdyn, symh, by, bz):
    from physics import tsyganenko_t96
    return tsyganenko_t96(times, gsm, pdyn, symh, by, bz)


# ============================================================================
# Pages and entry point
# ============================================================================

PAGE_TITLES = {
    'render_overview': "Event Overview",
    'render_time_series_analysis': "Time Series",
    'render_summary_analysis': "Data Quality and Statistics",
    'render_plasma_page': "Plasma Parameters",
    'render_context_page': "Location and Solar Wind",
    'render_psd_analysis': "Power Spectral Density (PSD)",
    'render_wavelet_analysis': "Wavelet Spectrogram",
    'render_pdf_analysis': "PDF and Moments",
    'render_sf_analysis': "Structure Functions",
    'render_phase_analysis': "Phase Coherence",
    'render_cascade_analysis': "Energy Cascade Rate",
    'render_pvi_analysis': "Partial Variance of Increments (PVI)",
}


SIDEBAR_TITLES = {'render_pvi_analysis': "Partial Var of Increments (PVI)"}       # shorter than on the page


# Form choices to keep while another page is shown (Streamlit drops the state of undrawn widgets)
_FORM_KEYS = {"inst_key", "probe", "fpi_species", "start_date", "end_date", "start_time", "end_time", "start_mode",
              "perf_telemetry", "example_event", "palette", "orb_plane", "orb_coord", "orb_probes", "orb_start_date",
              "orb_start_time", "orb_end_date", "orb_end_time"}
_FORM_PREFIXES = ("rate_", "dt_", "q_", "sp_", "c_")


# Pages that can show several plots one under another. True: the page works on a spacecraft, so a second plot
# needs a second one
_REPEATABLE = {'render_overview': False, 'render_plasma_page': True,
               'render_psd_analysis': False, 'render_wavelet_analysis': False, 'render_pdf_analysis': False,
               'render_sf_analysis': False, 'render_phase_analysis': False, 'render_cascade_analysis': True,
               'render_pvi_analysis': False}


MAX_PLOTS = 8


def _setting_names(page: str) -> list:
    """Widgets of a page that hold settings, not the choice of what is plotted."""
    return [n for n in st.session_state.get('_names_of', {}).get(page, ())
            if not n.endswith(('_dataset', '_context', '_col')) and not n.startswith(('axis_', 'ov_probe'))]


def _copy_settings(page: str, source: int, targets: list):
    S = st.session_state
    key = lambda name, number: f"{name}~{number}" if number else name
    for name in _setting_names(page):
        if key(name, source) in S:
            for t in targets:
                S[key(name, t)] = S[key(name, source)]
                S['_page_keys'].add(key(name, t))


def _add_plot(page: str):
    """A new plot at the end, with the settings of the last one."""
    S = st.session_state
    plots = S[f"plots_{page}"]
    S['plot_count'] = S.get('plot_count', 0) + 1       # numbers are never used twice, on any page
    _copy_settings(page, plots[-1], [S['plot_count']])
    plots.append(S['plot_count'])
    S[f"sel_{page}"] = S['plot_count']


def _remove_plot(page: str, number: int):
    """Remove a plot and forget its choices. The plot before it is shown next."""
    S = st.session_state
    plots = S[f"plots_{page}"]
    place = plots.index(number)
    S[f"plots_{page}"] = plots = [n for n in plots if n != number] or [0]
    for k in [k for k in S.get('_page_keys', set()) if k.endswith(f"~{number}")]:
        S['_page_keys'].discard(k)
        S.pop(k, None)
    S[f"sel_{page}"] = plots[max(0, place - 1)]


def _jump(page: str):
    """The user chose a plot: the page moves to it once it is drawn."""
    st.session_state['_jump'] = st.session_state.get(f"sel_{page}")


# Pages with the tables beside the figure: widths of the two columns
_BESIDE = {'render_pdf_analysis': [2, 1]}


def _render_repeated(fn, data, info):
    """A page with one plot, or several one under another.

    A bar at the top, which stays in view, chooses a plot. The controls of that plot follow, then the plots
    of the page as a single figure, then the tables and notes of the chosen plot."""
    global _PLOT, _POSITION, _STAGE
    page, S = fn.__name__, st.session_state
    plots = S.setdefault(f"plots_{page}", [0])
    if _REPEATABLE[page] and len(plots) > 1 and len(info.get('contexts') or []) < 2:
        plots[:] = plots[:1]         # the other spacecraft are no longer loaded
    n, sel = len(plots), f"sel_{page}"
    if S.get(sel) not in plots:
        S[sel] = plots[0]
    chosen = S[sel]
    top = st.container(key="plot_bar", gap=None)          # stays in view when there are several plots
    with top:
        adder = _head(PAGE_TITLES[page])
    if n > 1:
        bar = top.container(horizontal=True, gap="small", vertical_alignment="center", key="plot_tabs")
        bar.segmented_control("Plot", plots, key=sel, required=True, label_visibility="collapsed", on_change=_jump,
                              args=(page,), format_func=lambda m: f"Plot {plots.index(m) + 1}")
        bar.button("Remove This Plot", key=f"rm_{page}", on_click=_remove_plot, args=(page, chosen),
                   icon=":material/close:", type="tertiary")
        bar.button("Copy Settings to All Plots", key=f"same_{page}", on_click=_copy_settings,
                   icon=":material/content_copy:", type="tertiary",
                   args=(page, chosen, [m for m in plots if m != chosen]),
                   help="Everything except the dataset and variable")
        st.html("<style>" + ",".join(f'[data-testid="stLayoutWrapper"]:has(> .st-key-{part}_{m})' for part in ("pc", "pd", "pu")
                                        for m in plots if m != chosen)
                + "{display:none}</style>")
    # Every plot runs on every pass, so that its settings are kept; only those of the chosen one are visible
    controls = {m: st.container(key=f"pc_{m}") for m in plots}
    if page == 'render_psd_analysis':
        from plots import PSD_WIDTH
        middle, side = _beside(PSD_WIDTH, "psd")
    elif page in _BESIDE:
        middle, side = st.columns(_BESIDE[page], gap="medium")
    else:
        middle, side = st.container(), st.container()
    body = middle.container()
    details = {m: side.container(key=f"pd_{m}") for m in plots}
    under = {m: st.container(key=f"pu_{m}") for m in plots}
    _STAGE = _Stage(page, body, details, under)
    try:
        for _POSITION, _PLOT in enumerate(plots):
            if n > 1:
                details[_PLOT].caption(f"PLOT {_POSITION + 1}")
            with controls[_PLOT]:
                fn(data, info)
        _PLOT = _POSITION = 0
        jump = S.pop('_jump', None)
        _STAGE.draw(plots.index(jump) if jump in plots else None)
        drawn = bool(_STAGE.figures)
    finally:
        _PLOT, _POSITION, _STAGE = 0, 0, None
    if not drawn and n == 1 and not (_REPEATABLE[page] and info.get('contexts')):
        return                      # nothing to compare with
    alone = _REPEATABLE[page] and len(info.get('contexts') or []) < 2
    adder.button("Add Plot to This Figure", key=f"add_{page}", on_click=_add_plot, args=(page,), icon=":material/add:",
                 disabled=n >= MAX_PLOTS or alone,
                 help="Load a second spacecraft to compare it here" if alone else
                 f"At most {MAX_PLOTS} plots" if n >= MAX_PLOTS else
                 "One more plot in the same figure, under the others, with its own dataset, variable and settings")


def _analysis_page(fn):
    def run():
        data = st.session_state.get('data') or {}
        if not st.session_state.get('data_loaded') or not data:
            _head(PAGE_TITLES[fn.__name__])
            st.info("No data loaded yet. Choose an instrument and an interval first.")
            if st.button("Go to Load Data", type="primary"):
                _go('load')
            return
        info = st.session_state.get('download_info', {})
        if fn.__name__ in _REPEATABLE:
            _render_repeated(fn, data, info)
        else:
            fn(data, info)
    run.__name__ = f"page_{fn.__name__}"
    return run


def main():
    apply_custom_css()
    for k, v in (('data', None), ('data_loaded', False), ('download_info', {})):
        st.session_state.setdefault(k, v)
    keep = _FORM_KEYS | st.session_state.get('_page_keys', set())
    for k in list(st.session_state.keys()):
        if k in keep or k.startswith((*_FORM_PREFIXES, figure_settings.PREFIX, figure_settings.TIME_PREFIX,
                                         figure_settings.OPEN_PREFIX)):
            st.session_state[k] = st.session_state[k]

    def page(key, fn, path):
        PAGES[key] = st.Page(_analysis_page(fn), title=SIDEBAR_TITLES.get(fn.__name__, PAGE_TITLES[fn.__name__]),
                             url_path=path)
        return PAGES[key]
    PAGES['load'] = st.Page(render_data_loader, title="Load Data", url_path="load", default=True)
    nav = st.navigation({
        "Data": [PAGES['load']],
        "Interval": [page('overview', render_overview, 'overview'),
                     page('ts', render_time_series_analysis, 'time-series'),
                     page('summary', render_summary_analysis, 'summary')],
        "Plasma Environment": [page('context', render_context_page, 'solar-wind'),
                               page('plasma', render_plasma_page, 'plasma')],
        "Spectra": [page('psd', render_psd_analysis, 'psd'), page('wavelet', render_wavelet_analysis, 'wavelet')],
        "Intermittency and Cascade": [
            page('pdf', render_pdf_analysis, 'pdf'), page('sf', render_sf_analysis, 'structure-functions'),
            page('pvi', render_pvi_analysis, 'pvi'), page('phase', render_phase_analysis, 'phase-coherence'),
            page('cascade', render_cascade_analysis, 'cascade-rate')],
    }, position="sidebar", expanded=True)
    _open_link()
    _sync_link()
    # Logo for the top-left corner while the sidebar is collapsed (hidden otherwise, see styles.py)
    if st.button("MMS Turbulence Laboratory, home", key="main_logo"):
        _go('load')
    if err := st.session_state.pop('link_error', None):
        st.error(err)
    render_sidebar()
    nav.run()


if __name__ == "__main__":
    main()
