"""
The plot being drawn: its widget keys, and the place of its figures, tables and notes on the page.
"""

import threading

import streamlit as st

import figure_settings


class _Current(threading.local):
    """The plot being drawn. The page function runs once per plot, and the number of the plot goes into every widget
    key. Streamlit draws the page of every user in a thread of its own, so a thread-local is not shared by users."""
    plot = 0
    position = 0       # place of the plot on the page, from the top
    stage = None       # where the plots of the page put their figures and details, see Stage


current = _Current()


def plot_suffix() -> str:
    return f"~{current.plot}" if current.plot else ""


def widget_key(name: str) -> str:
    """Key of a widget of the current plot. Its value is kept while other pages are shown."""
    S = st.session_state
    S.setdefault('_page_keys', set()).add(name + plot_suffix())
    if current.stage is not None:
        S.setdefault('_names_of', {}).setdefault(current.stage.page, set()).add(name)
    return name + plot_suffix()


class Stage:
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


def show_figure(fig, key: str, scope: str = '', column=None, label: str = '', alone: bool = False):
    """Draw a figure with the box to change it. On pages with several plots, figures with the same key are drawn
    as one. scope: what the figure shows; alone: draw it right here."""
    from plots import combine_figures
    if current.stage is None or alone:
        figure_settings.show(combine_figures([fig], [label], [scope]), key + plot_suffix())
        return
    current.stage.slot(key, column)
    current.stage.figures.setdefault(key, []).append(dict(fig=fig, scope=scope, column=column,
                                                          label=label or scope.replace('/', ', ')))


def details_area():
    """Where the tables and notes of the current plot go, below or beside the figure."""
    return current.stage.details[current.plot]


def show_notes(text: str, title: str = "Method and Notes"):
    """Longer explanations, one click away."""
    page = current.stage.page if current.stage else "single"
    with st.expander(title, type="compact", key=f"quiet_{title}_{page}{plot_suffix()}"):
        st.caption(text)
