"""
The form that loads data from the SDC and CDAWeb.
"""

import streamlit as st

from catalog import INSTRUMENTS, RATE_LABELS, SPECIES_LABELS, coords_for, craft, quantities_for
from session.loading import or_none, run_load, set_form_time, spec_sdc
from session.request import TIME_FORMAT, add_spec, go_to, probe_list, remove_spec, spec_label
from ui.availability import render_availability
from ui.form_parts import latest_public_date, newest, step_heading, time_range_inputs
from ui.messages import show_problem
from ui.text import duration_text, fmt_bytes, fmt_eta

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
            set_form_time((t0, t1))
    st.session_state["example_event"] = None


@st.cache_data(show_spinner=False, ttl=600)
def _files_in_window(spec: dict, start, end):
    from downloader import sdc_files
    return sdc_files(spec, start, end)


@st.cache_data(show_spinner=False, ttl=120)
def _estimate(specs: list, probe_choice: str, start, end):
    """What a load downloads: see downloader.download_estimate, and the number of subsets cut by CDAWeb."""
    from downloader import download_estimate
    sdc = [s for sp in specs for p in probe_list(probe_choice) for s in spec_sdc(sp, p)]
    return download_estimate([s for s in sdc if not s['subset']], start, end) | {'subsets': sum(s['subset'] for s in sdc)}


def render_nasa_download_form():
    """Three steps: instrument, product, time range. Options come from catalog.py."""
    from downloader import sdc_is_down
    step_heading(1, "Instrument and Spacecraft")
    c_inst, c_probe = st.columns([3, 1])
    inst_key = c_inst.selectbox("Instrument", list(INSTRUMENTS), key="inst_key", format_func=lambda k: INSTRUMENTS[k].name)
    inst = INSTRUMENTS[inst_key]
    probe = c_probe.selectbox("Spacecraft", ["1", "2", "3", "4", "all"], key="probe",
                              format_func=lambda p: "All Four" if p == "all" else craft(p),
                              help="The four spacecraft fly in a tetrahedron, typically 10 to 160 km apart. "
                                   "All Four loads the same product on each, for overlays and formation shape.")
    probes = probe_list(probe)
    ref_probe = probes[0]
    st.caption(inst.desc)

    step_heading(2, "Data Product")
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
    latest = latest_public_date(product)
    st.caption(
        f"Files `{file_stem}`, level {level.upper()} (the public science level)"
        + (f", newest public file {latest}" if latest else "")
    )

    spec = dict(inst=inst_key, rate=rate, datatype=datatype or '', quantity=quantity,
                species=species, coord=coord)
    extras = st.session_state.setdefault("extra_products", [])
    if extras:
        st.markdown("<div class='form-note'>Load List</div>", unsafe_allow_html=True)
        for i, s_ in enumerate(extras):
            c_lbl, c_rm = st.columns([5, 1], vertical_alignment="center")
            c_lbl.markdown(f"<div class='load-item'>{spec_label(s_)}</div>", unsafe_allow_html=True)
            c_rm.button("Remove", key=f"rm_extra_{i}", on_click=remove_spec, args=(i,), type="tertiary")
    in_list = spec in extras
    st.button("Already in the Load List" if in_list else "Add to the Load List",
              on_click=add_spec, args=(spec,), disabled=in_list,
              help="Load several products for one interval. They are drawn as stacked panels on a shared time axis.")

    step_heading(3, "Time Range")
    st.selectbox("Known Events", [e[0] for e in EXAMPLE_EVENTS], index=None, key="example_event",
                 placeholder="Start from a published event (optional)", on_change=_use_example,
                 label_visibility="collapsed")
    st.caption("A known event fills in the dates and times only. Burst data exist for both events: set Data Rate "
               "to BRST above to use them.")
    if "start_date" not in st.session_state:
        from datetime import time as dtime
        st.session_state["start_date"] = st.session_state["end_date"] = newest(latest)
        st.session_state["start_time"], st.session_state["end_time"] = dtime(12, 0), dtime(12, 30)
    start, end = time_range_inputs()
    specs = extras + ([spec] if spec not in extras else [])
    plural = lambda n, word: f"{n} {word}{'s' if n != 1 else ''}"
    if end <= start:
        st.error("The end must be after the start. Change one of the two.")
    else:
        notes, warning = [f"Duration {duration_text(start, end)}"], ""
        if latest and f"{start:%Y-%m-%d}" > latest:
            notes.append(f"no public {inst.short} {rate.upper()} data after {latest} yet")
        elif (files := or_none(_files_in_window, product, start, end)) == []:
            notes.append("no files cover this window")
        elif files and rate == 'brst':
            times = ", ".join(t[11:16] for *_, t in files[:6]) + (" …" if len(files) > 6 else "")
            notes.append(f"{plural(len(files), 'burst segment')} in this window, starting {times}")
        est = or_none(_estimate, specs, probe, start, end) or {'files': 0, 'subsets': 0}
        if est['subsets'] and len(notes) == 1:       # nothing said that there are no data
            notes.append(f"{plural(est['subsets'], 'subset')} cut out by CDAWeb, usually a few seconds each")
        if est['files']:
            size = f"{plural(est['files'], 'file')}, {fmt_bytes(est['total'])}"
            if not est['missing']:
                notes.append(f"{size}, all in the local cache")
            elif est['seconds'] <= 40:
                notes.append(f"{size} to download, {fmt_eta(est['seconds'])}")
            else:
                warning = (f"Long first load: {size}, of which {fmt_bytes(est['missing'])} must be downloaded. Expect "
                           f"{fmt_eta(est['seconds'])}. Repeat loads read the local cache and take seconds. A shorter "
                           "window, survey rate or one spacecraft is faster.")
        st.caption(", ".join(notes))
        if warning:
            st.warning(warning)
        if sdc_is_down():
            st.warning("The MMS Science Data Center does not answer, so the newest date, the files in this window and the "
                       "download size are not shown. You can still try to load: survey data come from CDAWeb. Otherwise "
                       "come back in a few minutes.")
    render_availability(start, end, ref_probe, inst_key, rate, datatype or 'dis-moms')

    label = f"Load {len(specs)} Products" if len(specs) > 1 else f"Load {inst.short} Data"
    if st.button(label + (" on All Four Spacecraft" if probe == "all" else ""), type="primary", width="stretch", disabled=end <= start):
        trange = [start.strftime(TIME_FORMAT), end.strftime(TIME_FORMAT)]
        with st.spinner(f"Downloading {plural(len(specs) * len(probes), 'dataset')}"):
            errors = run_load(specs, probe, trange)
        if st.session_state.get('request') == {'specs': specs, 'probe': probe, 'trange': trange}:
            go_to('ts')
        else:
            show_problem("The data were not loaded", errors)
            if rate == 'brst':
                st.caption("Burst data exist only for selected intervals. The burst intervals for this "
                           "day are listed under the time range.")
    st.markdown("<div class='form-note'>Loaded data last for this session only. Export what you want to keep.</div>",
                unsafe_allow_html=True)
