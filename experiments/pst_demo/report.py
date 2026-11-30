"""Observed-history predictive checks and recovery for the learning task."""

from collections.abc import Callable
from typing import Any

import marimo as mo
import numpy as np
import pandas as pd

from actors.pst_rl import replay_latents
from analysis import pst_analysis as pa
from analysis import pst_plots as plots
from analysis.pst_fit import (
    personal_readout,
    posterior_predictive_curves,
    posterior_support_diagnostics,
    posterior_table,
)


def render_pst_check(
    state: dict[str, Any] | None,
    source: str,
    variant: str,
    data: pd.DataFrame | None,
    *,
    note: Callable,
    posterior_html: Callable,
    tiles: Callable,
) -> mo.Html:
    """Display only results for the currently selected dataset and model."""
    if state is None:
        return note(
            "Play a session or simulate participants, then fit the selected data.",
            kind="empty",
        )
    fit, info, rows = state["fit"], state["info"], state["rows"]
    parts = [mo.md(f"**{state['source']}** · {info['kept']} fitted learning choices")]
    if (
        source != state["source"]
        or variant != state["variant"]
        or not state["data"].equals(data)
    ):
        parts.append(
            note("The data or model changed. Refit to update this report.", kind="warn")
        )
        return mo.vstack(parts)
    if info["timeouts"] or info["anticipations"] or info["balancing"]:
        parts.append(
            note(
                f"Excluded {info['timeouts']} missed deadlines and {info['anticipations']} very early responses. "
                f"Removed {info['balancing']} trailing rows to give each participant the same number of usable trials.",
                kind="warn",
            )
        )
    if info["kept"] < 100:
        parts.append(
            note(
                "A short session gives little information about the learning rates. "
                "Their estimates can depend strongly on the priors.",
                kind="warn",
            )
        )
    if info["mixed_response_methods"]:
        parts.append(
            note(
                "This session mixes keys and clicks. The fit cannot distinguish their motor times.",
                kind="warn",
            )
        )
    if state["near_ceiling"]:
        parts.append(
            note(
                "Better-symbol choices reached at least 95% for every pair in the last block. "
                "Fast learning and strong value sensitivity can then look alike.",
                kind="warn",
            )
        )

    diag = state["diagnostics"]
    bfmi = f"{diag['min_bfmi']:.2f}" if np.isfinite(diag["min_bfmi"]) else "unavailable"
    details = {
        "Parameter estimates": posterior_html(posterior_table(fit)),
        "Model and sampler details": mo.md(
            f"The model uses HSSM’s approximate drift-diffusion likelihood and regularizing priors. "
            f"The likelihood conditions on answered trials and does not correct for missed deadlines. "
            f"Maximum R̂ was {diag['max_r_hat']:.3f}. Minimum bulk and tail effective sample sizes "
            f"were {diag['min_ess_bulk']:.0f} and {diag['min_ess_tail']:.0f}. Minimum BFMI was {bfmi}."
        ),
    }
    if not diag["ok"]:
        parts.append(
            note(
                " ".join(diag["issues"])
                + " Use four chains and try more warm-up and posterior draws in Sampler settings, then refit.",
                kind="danger",
                label="Sampler checks need attention.",
            )
        )
        return mo.vstack([*parts, mo.accordion(details)])

    with mo.status.spinner(
        title="Generating choices and response times from the fitted model…"
    ):
        support = posterior_support_diagnostics(fit, n_draws=40)
        ppc = posterior_predictive_curves(fit, rows, n_draws=40)
    if support["any_clipped"]:
        parts.append(
            note(
                "Some fitted trajectories reached the likelihood network’s limits. "
                "See the support check for the affected parameters.",
                kind="warn",
            )
        )
    details["Likelihood support"] = mo.md(
        "\n\n".join(
            f"**{name}** reached its limit on {item['clipped']} of {item['evaluations']} trial evaluations "
            f"({item['rate']:.1%}), across {item['affected_trajectories']} of {support['trajectories']} sampled participant trajectories."
            for name, item in support["parameters"].items()
        )
    )
    observed = rows.drop(columns="source", errors="ignore")
    parts.extend(
        [
            mo.md(
                "### Does the model reproduce how quickly participants learn each pair?"
            ),
            plots.learning_curve_chart(
                pa.learning_curves(data, rows=observed),
                ppc["choice"],
                title="Choosing the more frequently rewarded symbol",
            ),
            plots.rt_chart(
                pa.rt_curves(data, rows=observed), ppc["rt"], title="Time to choose"
            ),
            mo.md(
                "Blue points summarize choices in bins of ten presentations of each pair. The dark line is the predictive mean and "
                "the band spans the middle 90% of replicated summaries. Predictions use the feedback "
                "history each participant experienced. Look for a pair where the model learns earlier "
                "or later, or responds faster or slower, than the observations."
            ),
        ]
    )
    details["Predicted omissions"] = mo.md(
        f"In the replications, {ppc['timeout_rate']:.1%} of responses missed the deadline "
        f"and {ppc['anticipation_rate']:.1%} fell below the minimum response time."
    )
    first = rows.loc[rows.participant_id == rows.participant_id.iloc[0]]
    estimates = {
        name: float(np.median(values[:, 0]))
        for name, values in fit.participant_draws(np.arange(fit.n_samples)).items()
    }
    whose = (
        "your session" if source == "Your session" else "first simulated participant"
    )
    details["Learned values"] = plots.values_chart(
        replay_latents(first, estimates, fit.learner),
        title=f"Estimated symbol values ({whose})",
    )
    if source == "Your session":
        details["Session-level summary"] = tiles(
            [
                (item["topic"], item["value"], item["text"])
                for item in personal_readout(
                    fit, mixed_response_methods=info["mixed_response_methods"]
                )
            ],
            sentences=True,
        )
    if state["truth"] is not None:
        table = posterior_table(fit, state["truth"])
        target = "generating group centres" if fit.hierarchical else "generating values"
        details["Single-dataset recovery"] = mo.vstack(
            [
                mo.md(
                    f"**{int(table.recovered.sum())} of {len(table)}** {target} fall within their 94% posterior intervals. "
                    "The ticks mark the values used to simulate this dataset. Estimating bias or interval coverage requires repeated simulations."
                ),
                plots.recovery_chart(table),
                posterior_html(table),
            ]
        )
    return mo.vstack([*parts, mo.accordion(details)], gap=0.7)
