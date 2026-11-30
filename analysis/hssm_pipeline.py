# HSSM-oriented analysis pipeline for simulated and human behavioral data.
# Summarizes accuracy/RT by condition, fits drift-diffusion models, and extracts parameter tables.
# Called from the coherence marimo demo after ``ExperimentGenerator.simulate()`` produces rows.

from __future__ import annotations

import numpy as np
import pandas as pd
from xarray import DataTree

from experiments.coherence_demo.motion_coherence_export import prepare_motion_data


def summarize_behavior(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["stim_level"], as_index=False)
        .agg(
            acc=("correct", "mean"),
            rt_mean=("rt", "mean"),
            rt_med=("rt", "median"),
            n=("rt", "size"),
        )
        .sort_values("stim_level")
    )


def build_default_hssm_model(df: pd.DataFrame):
    import hssm

    include = [
        {
            "name": "v",
            "formula": "v ~ 1 + signed_coherence",
            "prior": {
                "Intercept": {"name": "Normal", "mu": 0.0, "sigma": 1.5},
                "signed_coherence": {"name": "Normal", "mu": 0.0, "sigma": 2.0},
            },
            "link": "identity",
        }
    ]
    return hssm.HSSM(data=prepare_motion_data(df), model="ddm", include=include)


def fit_hssm_model(
    df: pd.DataFrame, *, draws: int, tune: int, chains: int, seed: int | None = None
):
    model = build_default_hssm_model(df)
    idata = model.sample(
        draws=int(draws),
        tune=int(tune),
        chains=int(chains),
        cores=1,
        random_seed=seed,
        progressbar=True,
    )
    return model, idata


def summarize_posterior(idata: DataTree) -> pd.DataFrame:
    import arviz as az

    return az.summary(idata, round_to=3).rename_axis("Parameter").reset_index()


def motion_predictive_summary(
    data: pd.DataFrame, predictions: DataTree
) -> pd.DataFrame:
    """Compare observations with per-replication accuracy and mean RT at each strength."""
    frame = prepare_motion_data(data)
    joint = predictions.posterior_predictive["rt,response"].transpose(
        "chain", "draw", "__obs__", "rt,response_dim"
    )
    if joint.sizes["__obs__"] != len(frame) or joint.sizes["rt,response_dim"] != 2:
        raise ValueError(
            "Posterior predictions must include RT and choice for each fitted trial."
        )
    rt, choice = np.moveaxis(joint.values, -1, 0)
    valid = (rt > 0) & np.isfinite(rt) & np.isin(choice, [-1, 1])
    target = 2 * frame["correct_index"].to_numpy() - 1
    records = []
    for level, positions in frame.groupby("stim_level").indices.items():
        observed = frame.iloc[positions]
        mask = valid[..., positions]
        for measure, actual, replicated in (
            (
                "accuracy",
                observed.correct.mean(),
                choice[..., positions] == target[positions],
            ),
            ("rt", observed.rt.mean(), rt[..., positions]),
        ):
            count = mask.sum(axis=-1)
            total = np.where(mask, replicated, 0).sum(axis=-1)
            samples = total[count > 0] / count[count > 0]
            if not samples.size:
                raise ValueError(
                    f"No valid predictive responses at coherence {level:g}."
                )
            low, high = np.quantile(samples, [0.05, 0.95])
            records.append(
                {
                    "stim_level": level,
                    "measure": measure,
                    "observed": actual,
                    "predicted": samples.mean(),
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(records)


def summarize_drift_posterior(
    idata,
    stim_levels: list[float] | np.ndarray,
    *,
    prob: float = 0.95,
) -> pd.DataFrame:
    """Summarize posterior drift curve v(signed_coherence) from fitted coefficients."""
    posterior = idata.posterior
    var_names = list(posterior.data_vars)

    def pick_name(candidates: list[str], *, contains: list[str]) -> str:
        for name in candidates:
            if name in var_names:
                return name
        for name in var_names:
            lname = name.lower()
            if all(tok in lname for tok in contains):
                return name
        raise KeyError(
            f"Could not find posterior variable matching {contains}. Found: {var_names}"
        )

    intercept_name = pick_name(
        ["v_Intercept", "Intercept"], contains=["v", "intercept"]
    )
    slope_name = pick_name(
        ["v_signed_coherence", "signed_coherence"], contains=["v", "signed_coherence"]
    )

    intercept = posterior[intercept_name].values.reshape(-1)
    slope = posterior[slope_name].values.reshape(-1)

    levels = np.asarray(stim_levels, dtype=float)
    alpha = 1.0 - float(prob)
    lo_q = alpha / 2.0
    hi_q = 1.0 - lo_q

    rows: list[dict[str, float]] = []
    for level in levels:
        drift = intercept + slope * float(level)
        rows.append(
            {
                "signed_coherence": float(level),
                "v_mean": float(np.mean(drift)),
                "v_median": float(np.median(drift)),
                "v_lo": float(np.quantile(drift, lo_q)),
                "v_hi": float(np.quantile(drift, hi_q)),
            }
        )
    return pd.DataFrame(rows).sort_values("signed_coherence").reset_index(drop=True)


def summarize_drift_posterior_hssm_api(
    model,
    idata,
    stim_levels: list[float] | np.ndarray,
    *,
    prob: float = 0.95,
) -> pd.DataFrame:
    """Use HSSM/Bambi predict API to summarize posterior drift over stim levels."""
    levels = np.asarray(stim_levels, dtype=float)
    pred_data = pd.DataFrame({"signed_coherence": levels})
    pred_idata = model.sample_posterior_predictive(
        dt=idata,
        kind="response_params",
        data=pred_data,
        inplace=False,
        include_group_specific=False,
    )

    v_samples = pred_idata.posterior["v"].values
    # Expected shape is (chain, draw, observation); flatten first two dims.
    if v_samples.ndim != 3:
        raise ValueError(f"Unexpected drift sample shape for v: {v_samples.shape}")
    draws_by_obs = v_samples.reshape(-1, v_samples.shape[-1])

    alpha = 1.0 - float(prob)
    lo_q = alpha / 2.0
    hi_q = 1.0 - lo_q

    rows: list[dict[str, float]] = []
    for idx, level in enumerate(levels):
        drift = draws_by_obs[:, idx]
        rows.append(
            {
                "signed_coherence": float(level),
                "v_mean": float(np.mean(drift)),
                "v_median": float(np.median(drift)),
                "v_lo": float(np.quantile(drift, lo_q)),
                "v_hi": float(np.quantile(drift, hi_q)),
            }
        )
    return pd.DataFrame(rows).sort_values("signed_coherence").reset_index(drop=True)
