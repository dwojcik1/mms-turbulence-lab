"""
A request: the chosen products, spacecraft and interval, their names, and the link that reopens them.
"""

from datetime import date

import streamlit as st

from catalog import INSTRUMENTS, RATE_LABELS, SPECIES_LABELS, coords_for, crafts, quantities_for
from errors import DataError

MISSION_START = date(2015, 9, 1)   # first day of public science data
TIME_FORMAT = '%Y-%m-%d %H:%M:%S'
_LINK_FMT = '%Y-%m-%dT%H:%M:%S'
_LINK_HINT = "Copy the link again from Share Link in the sidebar, or choose the data in the form."


# The request lives in the address, so a link or a reload reopens the same products, spacecraft, interval
# and page: ?sc=1&t0=...&t1=...&p=inst,rate,datatype,quantity,species,coord
_SPEC_FIELDS = ('inst', 'rate', 'datatype', 'quantity', 'species', 'coord')


def go_to(page: str):
    """Open a page by its key in main.py and keep the loaded request in the address."""
    st.switch_page(st.session_state['pages'][page], query_params=share_params() or None)


def share_params() -> dict:
    req = st.session_state.get('request')
    if not st.session_state.get('data_loaded') or not req or not req['specs']:
        return {}
    return {'sc': req['probe'], 't0': req['trange'][0].replace(' ', 'T'), 't1': req['trange'][1].replace(' ', 'T'),
            'p': [",".join(str(sp.get(f) or '') for f in _SPEC_FIELDS) for sp in req['specs']]}


def request_from_link():
    """The request in the address, or None. Raises DataError for a malformed link."""
    from datetime import datetime
    qp = st.query_params
    if not {'sc', 't0', 't1', 'p'} <= set(qp.keys()):
        return None
    probe = qp.get('sc')
    if probe not in ('1', '2', '3', '4', 'all'):
        raise DataError(f"unknown spacecraft '{probe}'", _LINK_HINT)
    times = []
    for k in ('t0', 't1'):
        try:
            times.append(datetime.strptime(qp.get(k), _LINK_FMT))
        except ValueError:
            raise DataError(f"'{qp.get(k)}' is not a time like 2015-10-16T13:05:30", _LINK_HINT) from None
    t0, t1 = times
    if not t0 < t1:
        raise DataError("the interval ends before it starts", _LINK_HINT)
    if t0.date() < MISSION_START or t1.date() > date.today():
        raise DataError(f"the interval must lie between {MISSION_START}, when the MMS data begin, and today",
                        _LINK_HINT)
    specs = []
    for item in qp.get_all('p'):
        parts = item.split(',')
        if len(parts) != len(_SPEC_FIELDS):
            raise DataError(f"cannot read the product '{item}'", _LINK_HINT)
        spec = dict(zip(_SPEC_FIELDS, parts))
        if not _spec_ok(spec):
            raise DataError(f"unknown product '{item}'", _LINK_HINT)
        if spec not in specs:
            specs.append(spec)
    return {'specs': specs, 'probe': probe, 'trange': [t0.strftime(TIME_FORMAT), t1.strftime(TIME_FORMAT)]}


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


def share_link() -> str:
    from urllib.parse import urlencode
    base = (st.context.url or '').split('?')[0]
    return f"{base}?{urlencode(share_params(), doseq=True)}"


def interval_text(trange) -> str:
    t0, t1 = trange
    n = 16 if t0[17:] == t1[17:] == '00' else 19      # seconds only when there are any
    return f"{t0[:n]} – {t1[11:n] if t0[:10] == t1[:10] else t1[:n]}"


def request_summary(req: dict, loaded: list | None = None) -> tuple:
    """(products, spacecraft, time) of a request, or of the part of it that was loaded:
    loaded = [(spec, spacecraft), ...]."""
    if req.get('file'):
        return req['file'], '', ''
    loaded = loaded or [(sp, probe_list(req['probe'])) for sp in req['specs']]
    probes = {p for _, ps in loaded for p in ps}
    products = " + ".join(spec_label(sp) + ("" if len(ps) == len(probes) else f" ({crafts(ps)} only)") for sp, ps in loaded)
    return products, crafts(probes), interval_text(req['trange'])


def probe_list(choice: str) -> list:
    return ["1", "2", "3", "4"] if choice == "all" else [choice]


def spec_label(spec: dict) -> str:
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


def add_spec(spec: dict):
    extras = st.session_state.setdefault("extra_products", [])
    if spec not in extras:
        extras.append(dict(spec))


def remove_spec(i: int):
    extras = st.session_state.get("extra_products", [])
    if 0 <= i < len(extras):
        extras.pop(i)
