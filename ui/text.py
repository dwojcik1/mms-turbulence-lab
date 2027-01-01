"""
Times, sizes and small tables as text.
"""




def period_text(df) -> str:
    a, b = df.index[0], df.index[-1]
    if a.date() == b.date():
        return f"between {a:%H:%M:%S} and {b:%H:%M:%S} UT on {a.day} {a:%B %Y}"
    return f"between {a:%d %B %Y %H:%M} and {b:%d %B %Y %H:%M} UT"


def table_html(rows) -> str:
    return ("<table class='lab-stats'>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
            + "</table>")


def duration_text(start, end) -> str:
    seconds = int((end - start).total_seconds())
    if seconds <= 0:
        return ""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return " ".join(p for p in (f"{h} h" if h else "", f"{m} min" if m else "", f"{s} s" if s else "") if p)


def fmt_bytes(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


def fmt_eta(s: float) -> str:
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
