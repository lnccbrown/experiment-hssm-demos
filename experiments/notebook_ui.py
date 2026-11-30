"""Shared navigation and unscored trial illustrations for the experiment notebooks."""

from collections.abc import Iterable
from html import escape

import marimo as mo

SECTIONS = {
    f"#{name.lower()}": name for name in ("Play", "Simulate", "Explore", "Fit", "Check")
}

START_LINKS = (
    '<div class="exp-hero__steps"><a href="#play">Play a session</a>'
    '<a href="#simulate">Simulate participants</a></div>'
)


def step_header(title: str, lead: str, anchor: str) -> mo.Html:
    return mo.Html(
        f'<section class="exp-step" id="{escape(anchor)}"><div>'
        f'<h2 class="exp-step__title">{escape(title)}</h2>'
        f'<p class="exp-step__lead">{escape(lead)}</p></div></section>'
    )


def trial_flow(steps: Iterable[tuple[str, str, str]]) -> mo.Html:
    """Each card contains a title, rendered task stimulus, and plain-text caption."""
    cards = "".join(
        f'<li><h4>{escape(title)}</h4><div class="exp-trial__visual">{visual}</div>'
        f"<p>{escape(caption)}</p></li>"
        for title, visual, caption in steps
    )
    return mo.Html(f'<ol class="exp-trial" aria-label="One example trial">{cards}</ol>')


def fit_source_note(source: str, count: int, *, usable: int | None = None) -> mo.Html:
    if count:
        fitted = count if usable is None else usable
        return mo.md(
            f"**{source}** · {fitted:,} usable choices from {count:,} recorded trials."
        )
    action = (
        "[Play a session](#play)"
        if source == "Your session"
        else "[Simulate participants](#simulate)"
    )
    return mo.md(f"**{source}** · no trials yet. {action} or select the other source.")
