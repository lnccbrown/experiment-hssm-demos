from importlib import import_module

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from analysis.hssm_pipeline import summarize_drift_posterior, summarize_posterior
from experiments.coherence_demo.motion_coherence_export import (
    motion_trials_dataframe,
    prepare_motion_data,
)


def test_presented_motion_is_independent_of_choice_and_survives_old_exports():
    rows = [
        {
            "task": "motion_coherence",
            "rt": 400,
            "stim_level": level,
            "motion_direction": direction,
            "correct_index": target,
            "choice_index": choice,
            "correct": target == choice,
        }
        for level in (0, 0.8)
        for target, direction in enumerate(("left", "right"))
        for choice in (0, 1)
    ]
    actual = motion_trials_dataframe(rows)
    assert actual.correct_index.tolist() == [0, 0, 1, 1] * 2
    np.testing.assert_allclose(
        actual.signed_coherence, [0] * 4 + [-0.8, -0.8, 0.8, 0.8]
    )
    legacy = actual.drop(columns=["signed_coherence", "correct_index"])
    pd.testing.assert_frame_equal(prepare_motion_data(legacy), actual)
    with pytest.raises(ValueError, match="direction"):
        prepare_motion_data(actual.assign(correct_index=1))


def test_posterior_has_named_rows_and_drift_moves_toward_the_presented_side():
    rng = np.random.default_rng(1)
    intercept = rng.normal(0, 0.05, (2, 40))
    slope = rng.normal(2, 0.05, (2, 40))
    dt = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {
                    "v_Intercept": (("chain", "draw"), intercept),
                    "v_signed_coherence": (("chain", "draw"), slope),
                }
            )
        }
    )
    assert set(summarize_posterior(dt)["Parameter"]) == {
        "v_Intercept",
        "v_signed_coherence",
    }
    curve = summarize_drift_posterior(dt, [-0.8, 0, 0.8])
    np.testing.assert_allclose(
        curve.v_mean, intercept.mean() + curve.signed_coherence * slope.mean()
    )


def test_prediction_bands_compare_replicated_sessions_at_the_same_targets():
    from analysis.hssm_pipeline import motion_predictive_summary

    # At zero coherence the original target must still be known to score a choice.
    observed = pd.DataFrame(
        {"stim_level": [0, 0], "response": [-1, 1], "correct": [1, 1], "rt": [0.2, 0.4]}
    )
    draws = [[[[0.2, -1], [0.4, 1]], [[0.4, 1], [0.8, -1]]]]
    dt = xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset(
                {
                    "rt,response": (
                        ("chain", "draw", "__obs__", "rt,response_dim"),
                        draws,
                    )
                }
            )
        }
    )
    result = motion_predictive_summary(observed, dt).set_index("measure")
    np.testing.assert_allclose(
        result.loc["accuracy", ["observed", "predicted", "low", "high"]].astype(float),
        [1, 0.5, 0.05, 0.95],
    )
    np.testing.assert_allclose(
        result.loc["rt", ["observed", "predicted", "low", "high"]].astype(float),
        [0.3, 0.45, 0.315, 0.585],
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("notebook", "actor"),
    [
        ("ssm_coherence_demo", "DdmActor"),
        ("priorPredictive_coherence_demo", "PriorPredictiveActor"),
    ],
)
def test_real_motion_report_from_each_generator(notebook, actor):
    from experiments.coherence_demo.report import fit_motion_report, render_motion_check

    _, defs = import_module(f"experiments.coherence_demo.{notebook}").app.run()
    rng = np.random.default_rng(14)
    experiment = defs["ExperimentGenerator"]()
    for level in (0.2, 0.5, 0.8):
        experiment.add_trial_generator(
            defs["make_motion_coherence_trials"](n_trials=20, coherence=level, rng=rng)
        )
    participant = defs[actor](
        rng=rng, stimulus_to_strengths=defs["motion_stimulus_to_strengths"]
    )
    data = prepare_motion_data(
        pd.DataFrame(
            experiment.simulate(
                actor_factory=lambda _: participant, n_subjects=1, ndt=0.3
            )
        )
    )
    fit = fit_motion_report(
        data, "Simulated participants", draws=30, tune=40, chains=1, seed=11
    )
    assert "v_signed_coherence" in fit.parameters.Parameter.values
    assert len(fit.behavior) == 6
    assert (
        np.isfinite(fit.behavior[["observed", "predicted", "low", "high"]]).all().all()
    )
    from analysis.hssm_pipeline import summarize_drift_posterior_hssm_api
    from analysis.plotting import motion_predictive_chart

    curve = summarize_drift_posterior_hssm_api(
        fit.model, fit.predictions, [-0.8, 0, 0.8]
    )
    expected = summarize_drift_posterior(fit.predictions, [-0.8, 0, 0.8])
    np.testing.assert_allclose(curve.v_mean, expected.v_mean)
    assert (
        len(motion_predictive_chart(fit.behavior).to_dict(validate=True)["hconcat"])
        == 2
    )
    markup = render_motion_check(
        fit, fit.source, data, defs["matplotlib_image"], defs["table_html"]
    ).text
    assert (
        "One chain" in markup
        and "v_signed_coherence" in markup
        and "data:image/png" in markup
    )
    stale = render_motion_check(
        fit, "Your session", data, defs["matplotlib_image"], defs["table_html"]
    ).text
    assert "Fit them to update" in stale and "data:image/png" not in stale
