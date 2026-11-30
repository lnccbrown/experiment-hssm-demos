import marimo

__generated_with = "0.21.1"

# Marimo app: motion-coherence demo with ``PriorPredictiveActor`` (prior predictive + subject sampling).
# Entry point: ``marimo run experiments/coherence_demo/priorPredictive_coherence_demo.py``.

app = marimo.App(
    width="medium",
    css_file="../experiment_style.css",
    html_head_file="theme_head.html",
    app_title="Motion Coherence · Prior Predictive",
)


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo

    _notebook_dir = mo.notebook_dir()
    project_root = _notebook_dir.resolve().parents[1] if _notebook_dir else Path.cwd()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return mo, project_root


@app.cell
def _(project_root):
    import numpy as np
    import pandas as pd

    from actors.prior_predictive_subject_actor import PriorPredictiveActor
    from analysis.hssm_pipeline import (
        fit_hssm_model,
        summarize_behavior,
        summarize_posterior,
    )
    from analysis.plotting import behavior_summary_charts
    from experiments.coherence_demo.coherence_timeline import (
        build_coherence_demo_levels,
        build_coherence_timeline,
        coherence_runner_config,
    )
    from experiments.coherence_demo.motion_coherence_export import (
        FIT_DF_COLUMNS,
        motion_trials_dataframe,
        prepare_motion_data,
    )
    from renderers.motion_coherence.motion_coherence_stimulus import (
        motion_coherence_preview_iframe_html,
    )
    from runtime.embed import render_srcdoc_iframe
    from runtime.jspsych_export import create_jspsych_marimo_bridge
    from runtime.jspsych_runner import build_jspsych_runner_html
    from schemas.experimentGenerator import ExperimentGenerator
    from schemas.trial_generator import FactorTrialGenerator

    return (
        ExperimentGenerator,
        FIT_DF_COLUMNS,
        FactorTrialGenerator,
        PriorPredictiveActor,
        behavior_summary_charts,
        build_coherence_demo_levels,
        build_coherence_timeline,
        build_jspsych_runner_html,
        coherence_runner_config,
        create_jspsych_marimo_bridge,
        fit_hssm_model,
        motion_coherence_preview_iframe_html,
        motion_trials_dataframe,
        prepare_motion_data,
        np,
        pd,
        project_root,
        render_srcdoc_iframe,
        summarize_behavior,
        summarize_posterior,
    )


@app.cell
def _(mo):
    def step_header(number, title, lead, anchor):
        return mo.Html(
            f'<div class="exp-step" id="{anchor}">'
            f'<span class="exp-step__num">{number}</span>'
            f'<div><h2 class="exp-step__title">{title}</h2>'
            f'<p class="exp-step__lead">{lead}</p></div></div>'
        )

    def note(html, kind="hint", label=None):
        label_html = (
            f'<span class="exp-note__label">{label}</span> ' if label else ""
        )
        return mo.Html(
            f'<div class="exp-note exp-note--{kind}">{label_html}{html}</div>'
        )

    def tiles(items):
        cells = "".join(
            f'<div class="exp-stat">'
            f'<div class="exp-stat__label">{label}</div>'
            f'<div class="exp-stat__value">{value}</div>'
            f'<div class="exp-stat__caption">{caption}</div></div>'
            for label, value, caption in items
        )
        return mo.Html(f'<div class="exp-stats">{cells}</div>')

    def table_html(table):
        cols = list(table.columns)
        head = "".join(f"<th>{col}</th>" for col in cols)
        body = []
        for row in table.itertuples(index=False):
            cells = []
            for value in row:
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    cells.append(f'<td class="num">{value}</td>')
                else:
                    cells.append(f"<td>{value}</td>")
            body.append(f"<tr>{''.join(cells)}</tr>")
        return mo.Html(
            '<div class="exp-table-wrap">'
            f'<table class="exp-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>'
        )

    def matplotlib_image(plot_object):
        import base64
        import io

        import matplotlib.pyplot as plt

        figure = getattr(plot_object, "figure", None)
        if figure is None:
            figure = getattr(plot_object, "fig", None)
        if figure is None and hasattr(plot_object, "get_figure"):
            figure = plot_object.get_figure()
        if figure is None:
            figure = plot_object
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=145, bbox_inches="tight")
        plt.close(figure)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return mo.Html(
            f'<div class="exp-figure">'
            f'<img alt="HSSM model cartoon" src="data:image/png;base64,{encoded}" />'
            f"</div>"
        )

    return matplotlib_image, note, step_header, table_html, tiles


@app.cell
def _(mo):
    get_sim, set_sim = mo.state(None)
    get_fit, set_fit = mo.state(None)
    return get_fit, get_sim, set_fit, set_sim


@app.cell
def _(mo):
    mo.sidebar(
        [
            mo.md("### Motion Coherence"),
            mo.nav_menu(
                {
                    "#play": "1 · Play",
                    "#explore": "2 · Explore",
                    "#simulate": "3 · Simulate",
                    "#fit": "4 · Fit",
                    "#check": "5 · Check",
                },
                orientation="vertical",
            ),
        ],
        footer=mo.md(
            "<small>Actor: PriorPredictiveActor. Simulation: experiment generator. Fitting: HSSM.</small>"
        ),
    )
    return


@app.cell
def _(mo, project_root):
    import base64 as _base64

    _logo = _base64.b64encode(
        (project_root / "assets" / "logo" / "mobius_transparent.png").read_bytes()
    ).decode("ascii")
    _hook = _base64.b64encode(
        (
            project_root
            / "experiments"
            / "coherence_demo"
            / "assets"
            / "coherenceToDDMHook.png"
        ).read_bytes()
    ).decode("ascii")
    _steps = "".join(
        f'<a href="#{anchor}">{label}</a>'
        for anchor, label in [
            ("play", "1 · Play"),
            ("explore", "2 · Explore"),
            ("simulate", "3 · Simulate"),
            ("fit", "4 · Fit"),
            ("check", "5 · Check"),
        ]
    )
    mo.vstack(
        [
            mo.Html(
                '<div class="exp-hero">'
                f'<img class="exp-hero__logo" alt="HSSM" src="data:image/png;base64,{_logo}" />'
                "<h1>Motion Coherence · Prior Predictive</h1>"
                "<p>Set three coherence levels, try the left/right motion task in the browser, "
                "simulate participants with a prior-predictive actor, then fit an HSSM DDM "
                "whose drift depends on coherence.</p>"
                f'<div class="exp-hero__steps">{_steps}</div>'
                "</div>"
            ),
            mo.accordion(
                {
                    "What is being modeled?": mo.vstack(
                        [
                            mo.md(
                                r"""
**Task.** Binary left/right random-dot motion at three coherence levels (A/B/C).

**Actor.** `PriorPredictiveActor` draws subject parameters from Gaussian priors, then
simulates noisy evidence, an argmax (or lapse) choice, and coherence-scaled response times.

**Fit.** HSSM fits a DDM with drift \(v\) regressed on signed motion coherence.
"""
                            ),
                            mo.Html(
                                '<div class="exp-model-strip">'
                                '<img alt="Random dot motion linked to a drift diffusion model" '
                                f'src="data:image/png;base64,{_hook}" /></div>'
                            ),
                        ],
                        gap=0.6,
                    )
                }
            ),
        ],
        gap=0.6,
    )
    return


@app.cell
def _():
    MOTION_CANVAS_WIDTH = 500
    MOTION_CANVAS_HEIGHT = 260
    MOTION_PREVIEW_WIDTH = 220
    MOTION_PREVIEW_HEIGHT = 140
    MOTION_N_DOTS = 100
    MOTION_SPEED_PX_S = 120.0
    MOTION_SEED = 42
    return (
        MOTION_CANVAS_HEIGHT,
        MOTION_CANVAS_WIDTH,
        MOTION_N_DOTS,
        MOTION_PREVIEW_HEIGHT,
        MOTION_PREVIEW_WIDTH,
        MOTION_SEED,
        MOTION_SPEED_PX_S,
    )


@app.cell
def _(FactorTrialGenerator, np):
    def motion_stimulus_to_strengths(stimulus_factors: dict[str, object]) -> list[float]:
        coherence = float(
            stimulus_factors.get("coherence", stimulus_factors.get("stim_level", 0.0))
        )
        direction = str(stimulus_factors.get("motion_direction", "right"))
        if direction == "left":
            return [coherence, 0.0]
        return [0.0, coherence]

    def make_motion_coherence_trials(
        *,
        n_trials: int,
        coherence: float,
        display_params: dict[str, object] | None = None,
        presentation_duration_ms: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> FactorTrialGenerator:
        random = rng or np.random.default_rng()
        level = float(coherence)
        base_display = dict(display_params or {})
        generator = FactorTrialGenerator()
        for d in random.choice([-1, 1], size=int(n_trials)):
            motion = "left" if d < 0 else "right"
            correct_index = int(motion == "right")
            correct_key = "ArrowRight" if correct_index else "ArrowLeft"
            generator.add_trial(
                FactorTrialGenerator.generate_trials(
                    task="motion_coherence",
                    stimulus_factors={"coherence": level, "motion_direction": motion},
                    display_params=base_display,
                    presentation_duration_ms=presentation_duration_ms,
                    correct_index=correct_index,
                    choices=["ArrowLeft", "ArrowRight"],
                    correct_key=correct_key,
                    data={
                        "stim_level": level,
                        "motion_direction": motion,
                        "correct_response": correct_key,
                        "task": "motion_coherence",
                    },
                )
            )
        return generator

    return make_motion_coherence_trials, motion_stimulus_to_strengths


@app.cell
def _(mo):
    lvl1 = mo.ui.slider(0.0, 1.0, value=0.2, step=0.05, label="Coherence A (proportion)")
    lvl2 = mo.ui.slider(0.0, 1.0, value=0.5, step=0.05, label="Coherence B (proportion)")
    lvl3 = mo.ui.slider(0.0, 1.0, value=0.8, step=0.05, label="Coherence C (proportion)")
    dot_lifetime_s = mo.ui.number(
        start=0.01,
        stop=10.0,
        value=0.1,
        step=0.01,
        label="Dot lifetime (s)",
    )
    demo_trials_per_level = mo.ui.number(
        start=1,
        stop=20,
        value=5,
        label="Trials per level (demo)",
    )
    demo_restart = mo.ui.button(
        value=0, on_click=lambda value: value + 1, label="New session"
    )
    return demo_restart, demo_trials_per_level, dot_lifetime_s, lvl1, lvl2, lvl3


@app.cell
def _(
    MOTION_CANVAS_HEIGHT,
    MOTION_CANVAS_WIDTH,
    MOTION_N_DOTS,
    MOTION_PREVIEW_HEIGHT,
    MOTION_PREVIEW_WIDTH,
    MOTION_SEED,
    MOTION_SPEED_PX_S,
    build_coherence_demo_levels,
    build_coherence_timeline,
    build_jspsych_runner_html,
    coherence_runner_config,
    demo_restart,
    demo_trials_per_level,
    dot_lifetime_s,
    lvl1,
    lvl2,
    lvl3,
    make_motion_coherence_trials,
    mo,
    motion_coherence_preview_iframe_html,
    render_srcdoc_iframe,
    step_header,
):
    import secrets as _secrets

    # Do not depend on exported results: completing a demo must not rebuild its iframe.
    _ = demo_restart.value
    demo_session_id = _secrets.token_urlsafe(18)
    demo_iframe_id = f"coherence-demo-{demo_session_id}"
    _lifetime = max(0.01, float(dot_lifetime_s.value or 0.1))

    def preview(stim_level: float, label: str):
        html = motion_coherence_preview_iframe_html(
            float(stim_level),
            instance_label=label,
            n_dots=MOTION_N_DOTS,
            width=MOTION_PREVIEW_WIDTH,
            height=MOTION_PREVIEW_HEIGHT,
            seed=MOTION_SEED,
            speed_px_s=MOTION_SPEED_PX_S,
            dot_lifetime_s=_lifetime,
        )
        return mo.Html(html)

    a = max(0.0, min(1.0, float(lvl1.value)))
    b = max(0.0, min(1.0, float(lvl2.value)))
    c = max(0.0, min(1.0, float(lvl3.value)))
    reps = max(1, min(20, int(demo_trials_per_level.value or 5)))
    demo_levels = build_coherence_demo_levels(a, b, c, reps_per_level=reps)
    n_motion = len(demo_levels)
    _stimulus_params = {
        "n_dots": MOTION_N_DOTS,
        "speed_px_s": MOTION_SPEED_PX_S,
        "dot_lifetime_s": _lifetime,
        "canvas_width": MOTION_CANVAS_WIDTH,
        "canvas_height": MOTION_CANVAS_HEIGHT,
        "seed": MOTION_SEED,
    }
    demo_timeline = build_coherence_timeline(
        demo_levels,
        display_params=_stimulus_params,
        presentation_duration_ms=None,
        make_motion_coherence_trials=make_motion_coherence_trials,
    )
    demo_html = build_jspsych_runner_html(
        demo_timeline,
        config=coherence_runner_config(
            title="Motion coherence demo", session_id=demo_session_id
        ),
    )
    mo.vstack(
        [
            step_header(
                1,
                "Play",
                f"{reps} trials per level ({n_motion} motion trials). "
                "Preview coherence A/B/C, then run the browser demo with the arrow keys. "
                "Motion direction is random each trial.",
                "play",
            ),
            mo.hstack(
                [
                    mo.vstack([preview(lvl1.value, "A"), lvl1], gap=0.4),
                    mo.vstack([preview(lvl2.value, "B"), lvl2], gap=0.4),
                    mo.vstack([preview(lvl3.value, "C"), lvl3], gap=0.4),
                ],
                gap=1.0,
                justify="start",
                wrap=True,
            ),
            mo.hstack(
                [dot_lifetime_s, demo_trials_per_level, demo_restart],
                justify="start",
                align="end",
                gap=1.5,
                wrap=True,
            ),
            mo.Html(
                render_srcdoc_iframe(
                    demo_html,
                    title="Motion coherence demo",
                    height=520,
                    style="display:block;border:1px solid rgba(100,116,139,.3);border-radius:14px;",
                    iframe_id=demo_iframe_id,
                )
            ),
        ],
        gap=0.8,
    )
    return demo_iframe_id, demo_session_id


@app.cell
def _(create_jspsych_marimo_bridge, demo_iframe_id, demo_session_id):
    demo_results = create_jspsych_marimo_bridge(
        session_id=demo_session_id, iframe_id=demo_iframe_id
    )
    demo_results
    return demo_results,


@app.cell
def _(demo_results, motion_trials_dataframe):
    demo_df = motion_trials_dataframe(demo_results.value["rows_json"])
    return demo_df,


@app.cell
def _(demo_df, mo, note, tiles):
    if demo_df.empty:
        _demo_stats = note(
            "Finish the demo above to see your accuracy and response times here.",
            kind="empty",
        )
    else:
        _acc = float(demo_df["correct"].mean())
        _rt = float(demo_df["rt"].mean())
        _demo_stats = tiles(
            [
                ("Trials", f"{len(demo_df)}", "completed motion trials"),
                ("Accuracy", f"{_acc:.0%}", "correct choices"),
                ("Mean RT", f"{_rt:.2f} s", "across completed trials"),
            ]
        )
    mo.vstack([mo.md("#### Your demo"), _demo_stats], gap=0.5)
    return


@app.cell
def _(
    behavior_summary_charts,
    demo_df,
    get_sim,
    mo,
    note,
    pd,
    step_header,
    summarize_behavior,
    table_html,
    FIT_DF_COLUMNS,
):
    import altair as alt

    _stored = get_sim()
    _df = _stored if _stored is not None else pd.DataFrame(columns=FIT_DF_COLUMNS)
    _header = step_header(
        2,
        "Explore",
        "Compare accuracy and response times from your demo and simulated participants.",
        "explore",
    )
    _tabs: dict[str, object] = {}
    if not _df.empty:
        by = summarize_behavior(_df)
        by_labeled = by.rename(
            columns={
                "stim_level": "coherence (proportion)",
                "acc": "accuracy (proportion)",
                "rt_mean": "mean RT (s)",
                "rt_med": "median RT (s)",
                "n": "trials (count)",
            }
        )
        _tabs["Simulation"] = mo.vstack(
            [
                table_html(by_labeled),
                mo.ui.altair_chart(behavior_summary_charts(by, alt=alt)),
            ],
            gap=0.6,
        )
    if not demo_df.empty:
        by_demo = summarize_behavior(demo_df)
        by_demo_labeled = by_demo.rename(
            columns={
                "stim_level": "coherence (proportion)",
                "acc": "accuracy (proportion)",
                "rt_mean": "mean RT (s)",
                "rt_med": "median RT (s)",
                "n": "trials (count)",
            }
        )
        _tabs["Your demo"] = mo.vstack(
            [
                table_html(by_demo_labeled),
                mo.ui.altair_chart(behavior_summary_charts(by_demo, alt=alt)),
            ],
            gap=0.6,
        )
    if not _tabs:
        _body = note(
            "Run the demo (step 1) or simulation (step 3) to populate Explore.",
            kind="empty",
        )
    else:
        _body = mo.ui.tabs(_tabs)
    mo.vstack([_header, _body], gap=0.8)
    return


@app.cell
def _(mo):
    n_trials = mo.ui.number(
        start=10,
        stop=300,
        value=100,
        label="Trials per level (count)",
    )
    n_actors = mo.ui.number(
        start=1,
        stop=30,
        value=3,
        label="Participants (count)",
    )
    sigma0 = mo.ui.number(
        start=0.0,
        stop=2.0,
        value=0.0,
        step=0.05,
        label="σ₀ — noise floor (evidence SD)",
    )
    sigma_scale = mo.ui.number(
        start=0.0,
        stop=10.0,
        value=0.9,
        step=0.05,
        label="σ scale (evidence SD / coherence)",
    )
    lapse = mo.ui.number(
        start=0.0,
        stop=0.2,
        value=0.0,
        step=0.005,
        label="Lapse rate (proportion)",
    )
    ndt = mo.ui.number(
        start=0.05,
        stop=1.0,
        value=0.30,
        step=0.01,
        label="Non-decision time (s)",
    )
    rt_scale = mo.ui.number(
        start=0.05,
        stop=1.0,
        value=0.35,
        step=0.05,
        label="RT scale (s)",
    )
    rt_noise = mo.ui.number(
        start=0.0,
        stop=0.2,
        value=0.03,
        step=0.01,
        label="RT noise SD (s)",
    )
    sigma0_sd = mo.ui.number(
        start=0.0,
        stop=2.0,
        value=0.0,
        step=0.05,
        label="σ₀ sampling SD",
    )
    sigma_scale_sd = mo.ui.number(
        start=0.0,
        stop=2.0,
        value=0.0,
        step=0.05,
        label="σ scale sampling SD",
    )
    lapse_sd = mo.ui.number(
        start=0.0,
        stop=0.1,
        value=0.0,
        step=0.005,
        label="Lapse rate sampling SD",
    )
    ndt_sd = mo.ui.number(
        start=0.0,
        stop=0.5,
        value=0.0,
        step=0.01,
        label="NDT sampling SD (s)",
    )
    rt_scale_sd = mo.ui.number(
        start=0.0,
        stop=0.5,
        value=0.0,
        step=0.05,
        label="RT scale sampling SD (s)",
    )
    rt_noise_sd = mo.ui.number(
        start=0.0,
        stop=0.2,
        value=0.0,
        step=0.01,
        label="RT noise sampling SD (s)",
    )
    run_sim = mo.ui.run_button(label="Run simulation", kind="success")
    return (
        lapse,
        lapse_sd,
        n_actors,
        n_trials,
        ndt,
        ndt_sd,
        rt_noise,
        rt_noise_sd,
        rt_scale,
        rt_scale_sd,
        run_sim,
        sigma0,
        sigma0_sd,
        sigma_scale,
        sigma_scale_sd,
    )


@app.cell
def _(
    lapse,
    lapse_sd,
    mo,
    n_actors,
    n_trials,
    ndt,
    ndt_sd,
    rt_noise,
    rt_noise_sd,
    rt_scale,
    rt_scale_sd,
    run_sim,
    sigma0,
    sigma0_sd,
    sigma_scale,
    sigma_scale_sd,
    step_header,
):
    mo.vstack(
        [
            step_header(
                3,
                "Simulate",
                "Generate synthetic participants with PriorPredictiveActor, then compare them in Explore.",
                "simulate",
            ),
            mo.hstack(
                [n_trials, n_actors, run_sim],
                gap=1,
                justify="start",
                align="end",
                wrap=True,
            ),
            mo.accordion(
                {
                    "Actor means and sampling variance": mo.vstack(
                        [
                            mo.md("**Actor means**"),
                            mo.hstack([sigma0, sigma_scale, lapse], gap=1, wrap=True),
                            mo.hstack([ndt, rt_scale, rt_noise], gap=1, wrap=True),
                            mo.md("**Sampling variance**"),
                            mo.hstack(
                                [sigma0_sd, sigma_scale_sd, lapse_sd], gap=1, wrap=True
                            ),
                            mo.hstack(
                                [ndt_sd, rt_scale_sd, rt_noise_sd], gap=1, wrap=True
                            ),
                        ],
                        gap=0.6,
                    ),
                    "How the simulator works": mo.md(
                        """
**Experiment.** For each participant, every coherence level (A/B/C) is run with your chosen
trial count. Each trial is binary left/right motion with random direction.

**Actor.** Each participant draws prior predictive parameters from `PriorPredictiveActor`
(Gaussian means and SDs above), then uses the same forward model as `NAfcActor`: evidence
is weight × strength + noise, choices follow a lapse draw or `argmax`, and RT uses
non-decision time plus a coherence-scaled term.

**Output.** The trial table feeds Explore plots and (after fitting) HSSM.
"""
                    ),
                }
            ),
        ],
        gap=0.8,
    )
    return


@app.cell
def _(
    ExperimentGenerator,
    FIT_DF_COLUMNS,
    PriorPredictiveActor,
    get_sim,
    lapse,
    lapse_sd,
    lvl1,
    lvl2,
    lvl3,
    make_motion_coherence_trials,
    mo,
    motion_stimulus_to_strengths,
    n_actors,
    n_trials,
    ndt,
    ndt_sd,
    note,
    np,
    pd,
    rt_noise,
    rt_noise_sd,
    rt_scale,
    rt_scale_sd,
    prepare_motion_data,
    run_sim,
    set_sim,
    sigma0,
    sigma0_sd,
    sigma_scale,
    sigma_scale_sd,
):
    if run_sim.value:
        condition_levels = [max(0.0, float(s.value)) for s in (lvl1, lvl2, lvl3)]
        nT = max(10, min(300, int(n_trials.value or 100)))
        nS = max(1, min(30, int(n_actors.value or 3)))
        rng = np.random.default_rng(12345)
        experiment = ExperimentGenerator()
        for level in condition_levels:
            experiment.add_trial_generator(
                make_motion_coherence_trials(
                    n_trials=nT,
                    coherence=level,
                    rng=rng,
                )
            )

        def build_actor(_subj: int):
            obs_rng = np.random.default_rng(rng.integers(0, 2**32 - 1))
            return PriorPredictiveActor(
                sigma0_mean=float(sigma0.value),
                sigma0_sd=float(sigma0_sd.value),
                sigma_scale_mean=float(sigma_scale.value),
                sigma_scale_sd=float(sigma_scale_sd.value),
                lapse_rate_mean=float(lapse.value),
                lapse_rate_sd=float(lapse_sd.value),
                ndt_mean=float(ndt.value),
                ndt_sd=float(ndt_sd.value),
                rt_scale_mean=float(rt_scale.value),
                rt_scale_sd=float(rt_scale_sd.value),
                rt_noise_mean=float(rt_noise.value),
                rt_noise_sd=float(rt_noise_sd.value),
                evidence_weight=(1.0, 1.0),
                stimulus_to_strengths=motion_stimulus_to_strengths,
                rng=obs_rng,
            )

        rows = experiment.simulate(
            actor_factory=build_actor,
            n_subjects=nS,
            ndt=float(ndt.value),
        )
        set_sim(prepare_motion_data(pd.DataFrame(rows)))

    _stored = get_sim()
    df = _stored if _stored is not None else pd.DataFrame(columns=FIT_DF_COLUMNS)
    if df.empty:
        _sim_note = note(
            "Click <strong>Run simulation</strong> to generate synthetic data.",
            kind="empty",
        )
    else:
        _sim_note = note(
            f"Simulated <strong>{df['subj'].nunique()}</strong> participant(s), "
            f"<strong>{len(df)}</strong> trials.",
            kind="success",
        )
    _sim_note
    return df,


@app.cell
def _(mo):
    hssm_data_source = mo.ui.radio(
        options=["Simulated participants", "Your demo"],
        value="Simulated participants",
        label="Data to fit",
        inline=True,
    )
    fit_settings = mo.ui.dictionary(
        {
            "draws": mo.ui.number(
                start=100,
                stop=2000,
                step=100,
                value=600,
                label="Posterior draws",
            ),
            "tune": mo.ui.number(
                start=100,
                stop=2000,
                step=100,
                value=600,
                label="Warm-up draws",
            ),
            "chains": mo.ui.number(
                start=1,
                stop=4,
                step=1,
                value=2,
                label="Chains",
            ),
        }
    )
    run_fit = mo.ui.run_button(label="Run HSSM fit", kind="success")
    return fit_settings, hssm_data_source, run_fit


@app.cell
def _(fit_settings, hssm_data_source, mo, run_fit, step_header):
    mo.vstack(
        [
            step_header(
                4,
                "Fit",
                "Estimate an HSSM DDM with drift depending on coherence.",
                "fit",
            ),
            hssm_data_source,
            mo.accordion(
                {"Sampler settings": fit_settings.hstack(justify="start", gap=1, wrap=True)}
            ),
            run_fit,
        ],
        gap=0.8,
    )
    return


@app.cell
def _(
    demo_df,
    df,
    fit_hssm_model,
    fit_settings,
    hssm_data_source,
    mo,
    note,
    run_fit,
    set_fit,
    summarize_posterior,
):
    mo.stop(not run_fit.value)
    _use_demo = hssm_data_source.value == "Your demo"
    fit_df = demo_df if _use_demo else df
    mo.stop(
        fit_df.empty,
        note(
            "No data to fit yet: finish the demo (step 1) or run a simulation (step 3).",
            kind="warn",
        ),
    )
    _settings = {name: int(value) for name, value in fit_settings.value.items()}
    model, idata = fit_hssm_model(
        fit_df,
        draws=_settings["draws"],
        tune=_settings["tune"],
        chains=_settings["chains"],
    )
    summ = summarize_posterior(idata)
    set_fit(
        {
            "fit_df": fit_df,
            "model": model,
            "idata": idata,
            "summ": summ,
            "chains": _settings["chains"],
            "source": hssm_data_source.value,
        }
    )
    note(
        f"Fit complete on <strong>{hssm_data_source.value.lower()}</strong> "
        f"({len(fit_df)} trials).",
        kind="success",
    )
    return


@app.cell
def _(get_fit, matplotlib_image, mo, note, step_header, table_html):
    import hssm.plotting as _hplot

    _header = step_header(
        5,
        "Check",
        "Inspect the posterior and the HSSM model cartoon.",
        "check",
    )
    _fit = get_fit()
    if _fit is None:
        _body = note(
            "Run <strong>Run HSSM fit</strong> in step 4 to populate Check.",
            kind="empty",
        )
    else:
        _parts = [table_html(_fit["summ"])]
        if int(_fit["chains"]) < 2:
            _parts.append(
                note(
                    "Convergence diagnostics like <code>r_hat</code> require at least 2 chains; "
                    "current fit used 1 chain.",
                    kind="warn",
                )
            )
        _idata_pp = _fit["model"].sample_posterior_predictive(
            dt=_fit["idata"],
            inplace=False,
            include_group_specific=False,
            kind="response",
        )
        _ax_or_grid = _hplot.plot_model_cartoon(
            _fit["model"],
            dt=_idata_pp,
            data=_fit["fit_df"],
            predictive_group="posterior_predictive",
            plot_data=True,
            n_samples=20,
            uncertainty="band",
            bins=100,
            title="HSSM Model Cartoon",
            xlabel="Response time (s)",
        )
        _obj = (
            _ax_or_grid[0]
            if isinstance(_ax_or_grid, list) and _ax_or_grid
            else _ax_or_grid
        )
        _parts_tabs = {
            "Posterior": mo.vstack(_parts, gap=0.5),
            "Model cartoon": matplotlib_image(_obj),
        }
        _body = mo.ui.tabs(_parts_tabs)
    mo.vstack([_header, _body], gap=0.8)
    return


if __name__ == "__main__":
    app.run()
