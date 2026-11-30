"""Fit and display the same signed-evidence model in both motion notebooks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import marimo as mo
import numpy as np
import pandas as pd
from xarray import DataTree

from analysis.hssm_pipeline import (
    fit_hssm_model,
    motion_predictive_summary,
    summarize_posterior,
)
from analysis.plotting import motion_predictive_chart

if TYPE_CHECKING:
    import hssm


@dataclass
class MotionFit:
    source: str
    data: pd.DataFrame
    model: hssm.HSSM
    predictions: DataTree
    parameters: pd.DataFrame
    behavior: pd.DataFrame
    divergences: int


def fit_motion_report(
    data: pd.DataFrame,
    source: str,
    *,
    draws: int,
    tune: int,
    chains: int,
    seed: int | None = None,
) -> MotionFit:
    model, traces = fit_hssm_model(
        data, draws=draws, tune=tune, chains=chains, seed=seed
    )
    selected = np.linspace(0, draws - 1, min(100, draws), dtype=int)
    predictions = model.sample_posterior_predictive(
        dt=traces,
        inplace=False,
        include_group_specific=False,
        draws=selected,
    )
    return MotionFit(
        source,
        data.copy(),
        model,
        predictions,
        summarize_posterior(traces),
        motion_predictive_summary(data, predictions),
        int(traces.sample_stats.diverging.sum()),
    )


def render_motion_check(
    fit: MotionFit | None,
    source: str,
    data: pd.DataFrame,
    matplotlib_image: Callable,
    table_html: Callable,
) -> mo.Html:
    if fit is None:
        return mo.md(
            "Play a session or simulate participants, then fit the selected data."
        )
    snapshot = mo.md(f"**{fit.source}** · {len(fit.data)} fitted choices")
    if source != fit.source or not fit.data.equals(data):
        return mo.vstack(
            [
                snapshot,
                mo.callout(
                    "The selected data changed. Fit them to update this report.",
                    kind="warn",
                ),
            ]
        )
    warnings = []
    if fit.divergences:
        warnings.append(f"The sampler reported {fit.divergences} divergences.")
    if fit.predictions.posterior.sizes["chain"] < 2:
        warnings.append("One chain cannot establish agreement between chains.")
    elif not fit.parameters.r_hat.le(1.01).all():
        warnings.append(
            "Some chains disagree about parameter values. Treat the estimates cautiously."
        )
    if fit.data["signed_coherence"].nunique() < 2:
        warnings.append(
            "The fitted trials have only one signed motion level. They cannot identify the slope independently of the intercept."
        )
    if len(fit.data) < 30:
        warnings.append(
            "This short session gives little information about individual parameters."
        )
    parts = [snapshot]
    if warnings:
        parts.append(mo.callout(" ".join(warnings), kind="warn"))
    parts.extend(
        [
            mo.md(
                "### Does the model reproduce accuracy and response time as the dots become clearer?"
            ),
            mo.ui.altair_chart(motion_predictive_chart(fit.behavior)),
            mo.md(
                "Blue points show the fitted data. The dark line is the mean across replicated sessions, "
                "and the band spans the middle 90% of their summaries. Look for coherence levels where "
                "the observed accuracy or time consistently falls outside the band."
            ),
        ]
    )
    import hssm

    obs = int(np.argmax(fit.data["signed_coherence"].to_numpy()))
    trial = fit.data.iloc[obs]
    direction = "right" if trial.correct_index else "left"
    illustrative = hssm.plotting.plot_model_cartoon(
        fit.model,
        dt=fit.predictions,
        data=fit.data,
        obs=obs,
        n_samples=min(20, fit.predictions.posterior_predictive.sizes["draw"]),
        uncertainty="band",
        random_state=2,
        title="How evidence builds toward a choice",
        xlabel="Response time (s)",
    )
    parts.append(
        mo.accordion(
            {
                "Model cartoon": mo.vstack(
                    [
                        mo.md(
                            f"The decision paths use one {direction}ward trial at {trial.stim_level:.0%} coherence. "
                            "Predicted times use this trial’s conditions. The observed times pool all fitted trials."
                        ),
                        matplotlib_image(illustrative),
                    ]
                ),
                "Parameter estimates": mo.vstack(
                    [
                        mo.md(
                            "The drift intercept measures directional bias at zero coherence. The slope measures "
                            "how rapidly evidence shifts toward the presented direction as motion becomes clearer."
                        ),
                        table_html(fit.parameters),
                    ]
                ),
            }
        )
    )
    return mo.vstack(parts, gap=0.7)
