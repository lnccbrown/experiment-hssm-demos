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
        dict(
            task="motion_coherence",
            rt=400,
            stim_level=level,
            motion_direction=direction,
            correct_index=target,
            choice_index=choice,
            correct=target == choice,
        )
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
