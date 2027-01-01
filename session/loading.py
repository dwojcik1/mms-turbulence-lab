"""
Load a request into the session, from the form or from a link.
"""

from datetime import date

import numpy as np
import streamlit as st

import figure_settings
from catalog import INSTRUMENTS, RATE_WORDS, craft, resolve
from errors import LOAD_ERRORS, DataError, explained, NoData, problem_text
from session.request import MISSION_START, TIME_FORMAT, go_to, probe_list, request_from_link, share_params, spec_label
from session.timing import timed

LINK_MAX_DAYS = 3                  # a longer linked interval waits for a press of the Load button


def open_link():
    """Load the request in the address once per session, when nothing is loaded yet. A long
    interval only fills in the form: loading years of data would exhaust the server."""
    if st.session_state.get('data_loaded') or st.session_state.get('link_tried'):
        return
    st.session_state['link_tried'] = True
    from datetime import datetime, timedelta
    try:
        req = request_from_link()
    except DataError as e:
        st.session_state['link_error'] = problem_text("The link could not be opened", e)
        return
    if not req:
        return
    start, end = (datetime.strptime(t, TIME_FORMAT) for t in req['trange'])
    if end - start > timedelta(days=LINK_MAX_DAYS):
        _fill_form(req)
        st.session_state['link_error'] = (f"The linked interval is {(end - start).days} days long, so it was not loaded "
                                          "by itself. The form is filled in: check the interval and the download "
                                          "size, then load it.")
        go_to('load')
    with st.spinner("Loading the linked interval"):
        restore_request(req)
    if st.session_state.get('request') != req:
        st.session_state['link_error'] = problem_text("The linked interval was not loaded",
                                                      st.session_state.pop('sidebar_error', []))


def sync_link():
    """Keep the address in step with the loaded request, so it can be copied and shared."""
    want = share_params()
    if not want:
        if st.session_state.get('data_loaded') and 'p' in st.query_params:
            st.query_params.clear()     # an uploaded file has no link: drop that of the data before it
        return
    have = {k: (st.query_params.get_all(k) if k == 'p' else st.query_params.get(k)) for k in st.query_params.keys()}
    if have != want:
        st.query_params.from_dict(want)


def spec_sdc(spec: dict, probe: str) -> list:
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
        if not has_values(df):
            errors.append(NoData(f"{k}: no {'counts' if df.attrs.get('kind') == 'spectrogram' else 'valid values'} in "
                                 "this interval"))
            del datasets[k]
    return datasets


def has_values(df) -> bool:
    """Any finite value, or for an energy spectrum any counts."""
    v = df.to_numpy()
    return bool((v > 0).any() if df.attrs.get('kind') == 'spectrogram' else np.isfinite(v).any())


def _name_datasets(entries: list, with_label: bool, with_probe: bool) -> dict:
    """{name: DataFrame} for [(spec, spacecraft, key, DataFrame)]. When one name covers several
    products, the rate, coordinates or datatype that tell them apart are added: 'FGM B (burst) (MMS 1)'."""
    base = [f"{k} {df.attrs.get('label', '')}".strip() if with_label and df.attrs.get('kind') != 'spectrogram' else k
            for _, _, k, df in entries]
    tags = [(RATE_WORDS.get(sp['rate'], sp['rate']), df.attrs.get('coord') or '', (sp['datatype'] or '').upper())
            for sp, _, _, df in entries]
    out = {}
    for (_, p, _, df), name, tag in zip(entries, base, tags):
        same = {t for n, t in zip(base, tags) if n == name}
        extra = [t for i, t in enumerate(tag) if t and len({x[i] for x in same}) > 1]
        out[name + (f" ({', '.join(extra)})" if extra else "") + (f" ({craft(p)})" if with_probe else "")] = df
    return out


def run_load(specs: list, probe_choice: str, trange: list, keep_settings: bool = False) -> list:
    """Load every product on every chosen spacecraft into the session. Returns the errors, as DataErrors."""
    from downloader import in_parallel
    probes = probe_list(probe_choice)
    entries, got, errors = [], [], []

    def load(job):
        failed = []
        try:
            return _load_spec(*job, trange, failed), failed
        except LOAD_ERRORS as e:
            return {}, [explained(e)]
    jobs = [(sp, p) for sp in specs for p in probes]
    with timed("Download"):
        for (sp, p), (loaded, failed) in zip(jobs, in_parallel(load, jobs)):
            errors += [e.about(f"{spec_label(sp)}{f', {craft(p)}' if len(probes) > 1 else ''}") for e in failed]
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
        return errors or [NoData("no data in this interval")]
    S = st.session_state
    S.data = _name_datasets(entries, with_label=len(specs) > 1, with_probe=len(probes) > 1)
    S.data_loaded, S.subsample_cache, S.load_warnings = True, {}, errors
    S.download_info = {'contexts': [(p, tuple(trange)) for p in sorted({p for _, ps in got for p in ps})],
                       'loaded': got, 'trange': list(trange),
                       'sdc': [f for sp, ps in got for p in ps for f in spec_sdc(sp, p)]}
    req = {'specs': [dict(s) for s in specs], 'probe': probe_choice, 'trange': list(trange)}
    S.request = req
    S.history = ([req] + [h for h in S.get('history', []) if h != req])[:8]
    forget_page_settings(time_only=keep_settings)
    return errors


def forget_page_settings(time_only: bool = False):
    """New data: drop the limits on time axes, and unless the same products were only moved in time
    also the choices made on the analysis pages, whose defaults follow the data."""
    figure_settings.clear(time_only)
    if not time_only:
        for k in st.session_state.pop('_page_keys', set()):
            st.session_state.pop(k, None)
        for k in [k for k in st.session_state.keys() if str(k).startswith('plots_')]:
            del st.session_state[k]


def shift_request(direction: int):
    """Load the same products for the previous (-1) or next (+1) window of the same length."""
    from datetime import datetime
    req = st.session_state.get('request')
    if not req:
        return
    t0, t1 = (datetime.strptime(t, TIME_FORMAT) for t in req['trange'])
    d = (t1 - t0) * direction
    if (t0 + d).date() < MISSION_START or (t1 + d).date() > date.today():
        st.session_state['sidebar_error'] = [
            DataError(f"it would start before the MMS data begin, {MISSION_START}", "This is the first interval of this length.")
            if direction < 0 else DataError("it would end after today", "This is the last interval of this length so far.")]
        return
    new = [(t0 + d).strftime(TIME_FORMAT), (t1 + d).strftime(TIME_FORMAT)]
    errors = run_load(req['specs'], req['probe'], new, keep_settings=True)
    if st.session_state.get('request', {}).get('trange') != new:
        st.session_state['sidebar_error'] = errors
    else:
        set_form_time(new)


def set_form_time(trange):
    from datetime import datetime
    a, b = (datetime.strptime(t, TIME_FORMAT) for t in trange)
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
    set_form_time(req['trange'])


def restore_request(req: dict):
    """Put a past request back into the form and load it."""
    _fill_form(req)
    errors = run_load(req['specs'], req['probe'], req['trange'])
    if st.session_state.get('request') != req:
        st.session_state['sidebar_error'] = errors


def or_none(fn, *args):
    """The result of a request the page can do without, or None when it fails."""
    try:
        return fn(*args)
    except LOAD_ERRORS:
        return None
