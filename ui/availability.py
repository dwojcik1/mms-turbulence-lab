"""
What data exist on a day: files at every rate, burst intervals and their comments.
"""

import streamlit as st

from catalog import INSTRUMENTS, RATE_LABELS, craft
from session.loading import or_none
from ui.text import duration_text, fmt_bytes


@st.cache_data(show_spinner=False, ttl=1800)
def _day_events(day: str):
    """SDC events touching this UTC day (burst segments, survey regions, mode changes)."""
    from datetime import datetime, timedelta
    from downloader import sdc_events
    d0 = datetime.strptime(day, "%Y-%m-%d")
    ev = sdc_events(d0 - timedelta(days=1), d0 + timedelta(days=1))
    return ev[(ev['end'] >= d0) & (ev['start'] < d0 + timedelta(days=1))].reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=1800)
def _day_files(spec: dict, day: str):
    from downloader import sdc_day_files
    return sdc_day_files(spec, day)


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


def render_availability(start, end, probe: str, inst_key: str, rate: str, datatype: str):
    """What exists on the start date for this instrument: its files at every data rate,
    the burst intervals with their SITL comments, and the survey modes."""
    import pandas as pd
    import plotly.graph_objects as go
    from downloader import burst_intervals, sdc_is_down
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
        ev = or_none(_day_events, day)
        bursts = burst_intervals(ev) if ev is not None and not ev.empty else pd.DataFrame(
            columns=['start', 'end', 'segments', 'comment'])
        sc = f"mms{probe}"
        lanes = []
        for r in inst.rates:
            dts = inst.rates[r]
            d = datatype if datatype in dts else dts[0]
            spec = dict(probe=probe, instrument=inst.sdc_id or inst.key, rate=r, level=inst.level, descriptor=d)
            files = or_none(_day_files, spec, day)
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
                'description': [f"file {fmt_bytes(f[1])}" for f in files]}), _RATE_COLORS.get(r, '#1f77b4')))
        if ev is not None and 'brst' in inst.rates and not bursts.empty:
            lanes.append(("Burst (SITL)", bursts.rename(columns={'comment': 'description'}), '#2ca02c'))
        if ev is not None and inst_key != 'mec':
            lanes.append(("Fast survey", ev[(ev['type'] == 'SROI') & (ev['sc'] == sc)], '#1f77b4'))
        if ev is not None and inst_key == 'fpi':
            lanes.append(("FPI slow", ev[(ev['type'] == 'mode_change') & (ev['sc'] == sc)], '#9a9a9a'))
        lanes = [l for l in lanes if not l[1].empty]
        if not lanes:
            st.caption("The MMS Science Data Center does not answer, so it is not known what data exist on this day. Try "
                       "again in a few minutes." if sdc_is_down() else
                       f"There are no {inst.short} files of {craft(probe)} on this day. Choose another day or instrument.")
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
        st.caption(f"Shaded: the chosen window. File bars are {craft(probe)} {inst.short} files (hover for size); "
                   "burst intervals are taken on all four spacecraft at once.")
        if 'brst' not in inst.rates:
            return
        if bursts.empty:
            st.caption("No burst data were selected on this day." if ev is not None else
                       "The list of burst intervals could not be read from the SDC just now. Try again in a few minutes.")
            return
        table = pd.DataFrame({
            'Start': bursts['start'].dt.strftime('%H:%M:%S'),
            'End': bursts['end'].dt.strftime('%H:%M:%S'),
            'Length': [duration_text(a, b) for a, b in zip(bursts['start'], bursts['end'])],
            'Segments': bursts['segments'],
            'Scientist-in-the-Loop Comment': bursts['comment'],
        })
        st.session_state["_burst_rows"] = bursts
        st.dataframe(table, hide_index=True, width="stretch", key="burst_table",
                     on_select=_pick_burst_interval, selection_mode="single-row",
                     height=min(36 * (len(table) + 1) + 4, 320))
        st.caption("Pick a row to fill in that interval and set the data rate to burst")
