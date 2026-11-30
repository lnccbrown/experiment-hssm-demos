# marimo displays the final expression in each generated cell.
# ruff: noqa: B018, PLR1711
import marimo

__generated_with = "0.21.1"

# Marimo app: Probabilistic Selection Task with an RL-DDM (Pedersen, Frank & Biele, 2017).
# Play in the browser, explore learning curves, simulate players, fit with HSSM, illustrate recovery once.
# Entry point: ``marimo run experiments/pst_demo/pst_app.py``.

app = marimo.App(
    width="medium",
    css_file="../experiment_style.css",
    html_head_file="theme_head.html",
    app_title="Probabilistic Selection Task",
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

    from actors.pst_rl import (
        PRESETS,
        PSTLearner,
        final_values,
        simulate_players,
        simulate_test_phase,
        vary_players,
    )
    from analysis import pst_analysis as pa
    from analysis import pst_plots as plots
    from analysis.pst_fit import (
        fit_diagnostics,
        fit_pst,
    )
    from experiments.pst_demo.pst_export import pst_trials_dataframe
    from experiments.pst_demo.pst_timeline import (
        PST_MESSAGE_TYPE,
        build_pst_timeline,
        pst_learning_duration_text,
        pst_runner_config,
    )
    from renderers.pst_symbols import pst_css, symbol_gallery_html
    from runtime.embed import render_srcdoc_iframe
    from runtime.jspsych_export import create_jspsych_marimo_bridge
    from runtime.jspsych_runner import build_jspsych_runner_html
    from schemas.tasks.pst import make_schedule, pst_config_for_profile, symbol_label

    return (
        PRESETS,
        PSTLearner,
        PST_MESSAGE_TYPE,
        build_jspsych_runner_html,
        build_pst_timeline,
        create_jspsych_marimo_bridge,
        final_values,
        fit_diagnostics,
        fit_pst,
        make_schedule,
        np,
        pa,
        pd,
        plots,
        pst_config_for_profile,
        pst_css,
        pst_learning_duration_text,
        pst_runner_config,
        pst_trials_dataframe,
        render_srcdoc_iframe,
        simulate_players,
        simulate_test_phase,
        symbol_gallery_html,
        symbol_label,
        vary_players,
    )


@app.cell
def _(mo, np):
    from experiments.notebook_ui import step_header

    def note(html, kind="hint", label=None):
        """Compact message; kind is hint, empty, warn, danger or success (styles in pst_app.css)."""
        label_html = f'<span class="exp-note__label">{label}</span> ' if label else ""
        return mo.Html(
            f'<div class="exp-note exp-note--{kind}">{label_html}{html}</div>'
        )

    def tiles(items, *, sentences=False):
        """Number tiles from (label, value, caption); sentences=True gives wider tiles for a full sentence."""
        cells = "".join(
            f'<div class="exp-stat"><div class="exp-stat__label">{label}</div>'
            f'<div class="exp-stat__value">{value}</div><div class="exp-stat__caption">{caption}</div></div>'
            for label, value, caption in items
        )
        return mo.Html(
            f'<div class="exp-stats{" exp-stats--sentences" if sentences else ""}">{cells}</div>'
        )

    def posterior_html(table):
        has_truth = "true" in table.columns
        head = "<th>Parameter</th><th>Estimate</th><th>94% interval</th>"
        head += "<th>True value</th>" if has_truth else ""
        head += "<th>r&#770;</th><th>Bulk ESS</th><th>Tail ESS</th><th>MCSE</th>"
        body = []
        for row in table.itertuples(index=False):
            truth = ""
            if has_truth:
                mark = (
                    '<span class="exp-ok">&#10003;</span>'
                    if row.recovered
                    else '<span class="exp-miss">&#10007;</span>'
                )
                truth = f'<td class="num">{row.true:.3f} {mark}</td>'
            r_hat = "—" if not np.isfinite(row.r_hat) else f"{row.r_hat:.2f}"
            body.append(
                f"<tr><td>{row.parameter} <code>{row.symbol}</code>"
                f'<span class="meaning">{row.meaning}</span></td>'
                f'<td class="num">{row.estimate:.3f}</td>'
                f'<td class="num">{row.low:.3f} to {row.high:.3f}</td>{truth}'
                f'<td class="num">{r_hat}</td><td class="num">{row.ess_bulk:.0f}</td>'
                f'<td class="num">{row.ess_tail:.0f}</td>'
                f'<td class="num">{row.mcse_mean:.3f}</td></tr>'
            )
        return mo.vstack(
            [
                mo.Html(
                    f'<table class="exp-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'
                ),
                mo.md(
                    "<small>Estimate = posterior mean. With four chains, r&#770; should be ≤ 1.01; effective sample "
                    "size (ESS) and Monte Carlo standard error (MCSE) quantify numerical precision.</small>"
                ),
            ],
            gap=0.3,
        )

    return note, posterior_html, step_header, tiles


@app.cell
def _(mo):
    get_sim, set_sim = mo.state(None)
    get_fit, set_fit = mo.state(None)
    return get_fit, get_sim, set_fit, set_sim


@app.cell
def _(mo, project_root):
    from experiments.notebook_ui import SECTIONS
    from experiments.tasks_demo.task_switcher import TASK_PST, sidebar_task_header

    mo.sidebar(
        [
            sidebar_task_header(mo, current=TASK_PST, project_root=project_root),
            mo.nav_menu(
                SECTIONS,
                orientation="vertical",
            ),
        ],
        footer=mo.md(
            "<small>Model: Pedersen, Frank & Biele (2017). Simulation: ssm-simulators. Fitting: HSSM.</small>"
        ),
    )
    return


@app.cell
def _(mo, project_root, pst_css):
    import base64 as _base64

    _logo = _base64.b64encode(
        (project_root / "assets" / "logo" / "mobius_transparent.png").read_bytes()
    ).decode("ascii")
    from experiments.notebook_ui import START_LINKS

    mo.vstack(
        [
            mo.Html(f"<style>{pst_css()}</style>"),
            mo.Html(
                '<div class="exp-hero">'
                f'<img class="exp-hero__logo" alt="HSSM" src="data:image/png;base64,{_logo}" />'
                "<h1>Probabilistic Selection Task</h1>"
                "<p>Learn which of two symbols usually earns a point. Play a shortened session or simulate participants, "
                "then use choices and response times to see how learning unfolds.</p>"
                f"{START_LINKS}"
                "</div>"
            ),
            mo.accordion(
                {
                    "How the model works": mo.md(
                        """
**Values.** Every symbol has a value that starts at 0. After each choice, the chosen symbol's value
moves toward the outcome (1 for *Correct!*, 0 for *Incorrect*): value ← value + η × (outcome − value).
The step is η⁺ after a pleasant surprise and η⁻ after an unpleasant one.

**Decisions.** Drift is the rate at which evidence accumulates toward a choice. The model gives the better symbol drift v = m × (its value − the other value),
with noise, until it reaches a boundary. More caution (a higher boundary) means slower but more accurate
answers, and caution can change during the game: a(t) = bb × (t / 10)^bp. A fixed t seconds are added
for processes outside evidence accumulation. Computed v and a are limited to the DDM likelihood network's
validated support (v: −3 to 3; a: 0.3 to 2.5).

**Why it helps.** One set of numbers explains the learning curve *and* the response times: as the values
separate, the drift grows, so answers become both more accurate and faster.

This is "Model 6" of Pedersen, Frank & Biele (2017), *The drift diffusion model as the choice rule in
reinforcement learning*, the best of eight variants for adults with ADHD. Players are simulated with
ssm-simulators; fits use HSSM's built-in differentiable DDM likelihood network. This interactive task uses
shorter default training than the cited protocol, so it is a teaching variant rather than an exact replication.
"""
                    )
                }
            ),
        ],
        gap=0.6,
    )
    return


@app.cell
def _(mo):
    symbol_set = mo.ui.dropdown(
        {"Hiragana (original task)": "hiragana", "Shapes": "shapes"},
        value="Hiragana (original task)",
        label="Symbols",
    )
    game_length = mo.ui.dropdown(
        {
            "Quick · 30–60 learning choices": "quick",
            "Thorough · 120–240 learning choices": "thorough",
        },
        value="Quick · 30–60 learning choices",
        label="Game length",
    )
    with_practice = mo.ui.switch(value=True, label="Practice round")
    with_test = mo.ui.switch(value=False, label="All-pairs final round")
    new_game = mo.ui.button(value=0, on_click=lambda count: count + 1, label="New game")
    return game_length, new_game, symbol_set, with_practice, with_test


@app.cell
def _(
    build_jspsych_runner_html,
    build_pst_timeline,
    game_length,
    make_schedule,
    mo,
    new_game,
    np,
    pst_config_for_profile,
    pst_learning_duration_text,
    pst_runner_config,
    render_srcdoc_iframe,
    step_header,
    symbol_set,
    with_practice,
    with_test,
):
    import secrets as _secrets

    # This cell must not depend on the game's results: re-running it restarts the game.
    _ = new_game.value
    game_session_id = _secrets.token_urlsafe(18)
    game_iframe_id = f"pst-game-{game_session_id}"
    _config = pst_config_for_profile(game_length.value, symbol_set=symbol_set.value)
    game_options = {
        "include_practice": bool(with_practice.value),
        "include_test": bool(with_test.value),
    }
    game_schedule = make_schedule(
        _config, seed=int(np.random.default_rng().integers(2**31 - 1))
    )
    _timeline = build_pst_timeline(game_schedule, **game_options)
    _html = build_jspsych_runner_html(
        _timeline, config=pst_runner_config(session_id=game_session_id)
    )
    from experiments.notebook_ui import trial_flow
    from renderers.pst_symbols import example_cards_html

    _practice = game_schedule.glyphs[_config.n_symbols : _config.n_symbols + 2]
    _pair = example_cards_html(_practice, _config.symbol_set)
    _steps = [
        (
            "See a pair",
            _pair,
            "Symbols return in pairs. Learn which symbol pays more often.",
        ),
        (
            "Choose",
            "<kbd>←</kbd> &nbsp; <kbd>→</kbd>",
            "Press an arrow key or click a symbol. The game records the choice and how long it took.",
        ),
        (
            "Get feedback",
            "<span>Correct! +1</span>",
            "A point means this choice was rewarded. Even the better symbol can earn zero on a trial.",
        ),
        (
            "Meet the pair again",
            _pair,
            "Use earlier outcomes when you next see this pair.",
        ),
    ]
    if game_options["include_test"]:
        _steps.append(
            (
                "Final round",
                "<span>New pairs</span>",
                "Choose among familiar symbols in new combinations. This round gives no feedback.",
            )
        )
    _duration = pst_learning_duration_text(_config)
    _profile = "Quick" if game_length.value == "quick" else "Thorough"
    mo.vstack(
        [
            step_header(
                "Play",
                f"Which symbol earns points more often? The {_profile.lower()} profile includes {_duration} of learning.",
                "play",
            ),
            mo.hstack(
                [symbol_set, game_length, with_practice, with_test, new_game],
                justify="start",
                align="center",
                gap=1.5,
                wrap=True,
            ),
            trial_flow(_steps),
            mo.Html(
                render_srcdoc_iframe(
                    _html,
                    title="Probabilistic Selection Task",
                    height=470,
                    style="display:block;border:1px solid rgba(100,116,139,0.3);border-radius:14px;",
                    iframe_id=game_iframe_id,
                )
            ),
        ],
        gap=0.8,
    )
    return game_iframe_id, game_options, game_schedule, game_session_id


@app.cell
def _(PST_MESSAGE_TYPE, create_jspsych_marimo_bridge, game_iframe_id, game_session_id):
    game_results = create_jspsych_marimo_bridge(
        message_type=PST_MESSAGE_TYPE,
        session_id=game_session_id,
        iframe_id=game_iframe_id,
    )
    game_results
    return (game_results,)


@app.cell
def _(game_options, game_results, game_schedule, pst_trials_dataframe):
    human_df = pst_trials_dataframe(
        game_results.value["rows_json"],
        schedule=game_schedule,
        require_complete=True,
        **game_options,
    ).assign(source="Your session")
    return (human_df,)


@app.cell
def _(human_df, mo, note, np, pa, tiles):
    if human_df.empty:
        _out = note(
            "When you finish the game, your results appear here and in the steps below.",
            kind="empty",
        )
    else:
        _s = pa.session_stats(human_df)
        _blocks = f"{_s['blocks']} block{'s' if _s['blocks'] != 1 else ''}"
        _items = [
            ("Points", _s["points"], f"{_blocks}, {_s['trials']} choices"),
            ("Better symbol chosen", f"{_s['accuracy']:.0%}", "learning phase"),
            ("Average response time", f"{_s['mean_rt']:.2f} s", "learning phase"),
        ]
        if not np.isnan(_s["choose_A"]):
            _items += [
                ("Best symbol chosen", f"{_s['choose_A']:.0%}", "final round"),
                ("Worst symbol avoided", f"{_s['avoid_B']:.0%}", "final round"),
            ]
        _out = mo.vstack(
            [mo.Html('<h4 class="exp-subhead">Your session</h4>'), tiles(_items)],
            gap=0.5,
        )
    _out
    return


@app.cell
def _(PRESETS, mo):
    preset = mo.ui.dropdown(
        list(PRESETS), value="Recovery study, middle values", label="Start from"
    )
    return (preset,)


@app.cell
def _(PRESETS, game_schedule, mo, preset):
    _p = PRESETS[preset.value]
    sim_params = mo.ui.dictionary(
        {
            "eta_pos": mo.ui.number(
                0.001,
                0.999,
                0.001,
                round(_p["eta_pos"], 3),
                label="η⁺ learning from wins",
            ),
            "eta_neg": mo.ui.number(
                0.001,
                0.999,
                0.001,
                round(_p["eta_neg"], 3),
                label="η⁻ learning from losses",
            ),
            "m": mo.ui.number(
                0.1, 10.0, 0.001, round(_p["m"], 3), label="m value sensitivity"
            ),
            "bb": mo.ui.number(0.3, 2.5, 0.001, round(_p["bb"], 3), label="bb caution"),
            "bp": mo.ui.number(
                -0.5, 0.5, 0.001, round(_p["bp"], 3), label="bp change in caution"
            ),
            "t": mo.ui.number(
                0.2, 1.0, 0.001, round(_p["t"], 3), label="t non-decision time (s)"
            ),
        }
    )
    n_players = mo.ui.number(1, 20, 1, 5, label="Participants")
    sim_blocks = mo.ui.number(
        1,
        6,
        1,
        game_schedule.config.max_blocks,
        label=f"Blocks of {game_schedule.config.block_length} choices",
    )
    spread = mo.ui.slider(
        0.0, 0.5, 0.05, 0.0, show_value=True, label="Individual differences"
    )
    run_sim = mo.ui.run_button(label="Simulate participants", kind="success")
    return n_players, run_sim, sim_blocks, sim_params, spread


@app.cell
def _(mo, n_players, preset, run_sim, sim_blocks, sim_params, spread, step_header):
    mo.vstack(
        [
            step_header(
                "Simulate",
                "How quickly would participants learn under different assumptions about how they use feedback?",
                "simulate",
            ),
            mo.hstack(
                [preset, n_players, sim_blocks, spread],
                justify="start",
                align="end",
                gap=1.5,
                wrap=True,
            ),
            mo.accordion(
                {
                    "Learning and decision settings": sim_params.hstack(
                        justify="start", gap=1, wrap=True
                    )
                }
            ),
            run_sim,
        ],
        gap=0.8,
    )
    return


@app.cell
def _(
    final_values,
    game_options,
    game_schedule,
    make_schedule,
    mo,
    n_players,
    np,
    pd,
    run_sim,
    set_sim,
    sim_blocks,
    sim_params,
    simulate_players,
    simulate_test_phase,
    spread,
    vary_players,
):
    import dataclasses as _dataclasses

    mo.stop(not run_sim.value)
    _theta = {name: float(value) for name, value in sim_params.value.items()}
    _n, _blocks = int(n_players.value), int(sim_blocks.value)
    _seed = int(np.random.default_rng().integers(2**31 - 1))
    _players = vary_players(
        _theta, n_players=_n, spread=float(spread.value), seed=_seed
    )
    _config = _dataclasses.replace(
        game_schedule.config, min_blocks=_blocks, max_blocks=_blocks
    )
    with mo.status.spinner(title="Simulating players…"):
        _learning = simulate_players(
            _players, config=_config, n_blocks=_blocks, seed=_seed
        )
        _final = (
            [
                simulate_test_phase(
                    final_values(_learning[_learning["participant_id"] == i], p),
                    p,
                    make_schedule(_config, seed=_seed + i),
                    last_learning_trial=_blocks * _config.block_length,
                    participant_id=i,
                    seed=_seed + i,
                )
                for i, p in enumerate(_players)
            ]
            if game_options["include_test"]
            else []
        )
    set_sim(
        {
            "df": pd.concat([_learning, *_final], ignore_index=True).assign(
                source="Simulated participants"
            ),
            "theta": _theta,
            "players": _players,
            "spread": float(spread.value),
            "n": _n,
            "blocks": _blocks,
            "choices_per_player": _blocks * _config.block_length,
        }
    )
    return


@app.cell
def _(get_sim, mo, pa, plots):
    _sim = get_sim()
    if _sim is None:
        _out = None
    else:
        _stats = pa.session_stats(_sim["df"])
        _acc = " · ".join(
            f"{pair} {acc:.0%}"
            for pair, acc in sorted(_stats["last_block_accuracy"].items())
        )
        _variation = (
            f", with individual differences (spread {_sim['spread']:.2f})"
            if _sim["spread"] > 0
            else ""
        )
        _out = mo.vstack(
            [
                mo.md(
                    f"Simulated **{_sim['n']} participant(s)** × {_sim['choices_per_player']} choices{_variation}. "
                    f"Last block: {_acc}; average response time {_stats['mean_rt']:.2f} s; "
                    f"{_stats['timeouts']} deadline omission(s). Open Explore to compare the learning curves."
                ),
                plots.learning_curve_chart(
                    pa.learning_curves(_sim["df"]), title="Simulated participants"
                ),
            ]
        )
    _out
    return


@app.cell
def _(
    game_schedule,
    get_sim,
    human_df,
    mo,
    note,
    pa,
    pd,
    plots,
    step_header,
    symbol_gallery_html,
    symbol_label,
):
    _sim = get_sim()
    _frames = [
        f
        for f in (human_df, None if _sim is None else _sim["df"])
        if f is not None and not f.empty
    ]
    _header = step_header(
        "Explore",
        "Do participants choose the better symbol more often and respond faster as they learn?",
        "explore",
    )
    _config = game_schedule.config
    _probs = _config.reward_probabilities()
    _gallery = symbol_gallery_html(
        [
            (
                game_schedule.glyphs[i],
                symbol_label(i),
                f"rewarded {round(100 * _probs[i])}%",
            )
            for i in range(_config.n_symbols)
        ],
        _config.symbol_set,
    )
    if not _frames:
        _body = note(
            "Play a session or simulate participants to see learning curves and response times.",
            kind="empty",
        )
    else:
        _data = pd.concat(_frames, ignore_index=True)
        _own = "Your session" if not human_df.empty else "Simulated participants"
        _tabs = {
            "Learning": mo.vstack(
                [
                    plots.learning_curve_chart(
                        pa.learning_curves(_data),
                        title="Better-symbol choices over the game",
                    ),
                    note(
                        "Compare the easy 80/20 pair (AB) with the hard 60/40 pair "
                        "(EF). Does one pair take longer to learn? Dashed lines show simulated "
                        "participants.",
                        label="What to look for:",
                    ),
                ]
            ),
            "Response times": mo.vstack(
                [
                    plots.rt_chart(pa.rt_curves(_data)),
                    plots.signed_rt_chart(
                        pa.signed_rts(_data[_data["source"] == _own]),
                        title=f"Response times by choice ({_own.lower()})",
                    ),
                    note(
                        "Answers usually speed up as the two symbols' values separate, and choices of the worse symbol "
                        "(negative side) become rarer.",
                        label="What to look for:",
                    ),
                ]
            ),
        }
        _final = pa.final_round_summary(_data)
        if not _final.empty:
            _tabs["Final round"] = mo.vstack(
                [
                    plots.test_phase_chart(_final),
                    note(
                        "The final round has no feedback. Choose-A and avoid-B are conventionally associated with "
                        "learning from positive and negative outcomes, respectively, but neither is a pure measure "
                        "of one learning process. Chance is 50%.",
                        label="What to look for:",
                    ),
                ]
            )
        if not human_df.empty:
            _tabs["Symbols"] = mo.vstack(
                [
                    mo.md(
                        "How often each symbol in your session earned a point, in expectation."
                    ),
                    mo.Html(_gallery),
                ]
            )
        _body = mo.ui.tabs(_tabs)
    mo.vstack([_header, _body], gap=0.8)
    return


@app.cell
def _(mo):
    fit_source = mo.ui.radio(
        ["Your session", "Simulated participants"],
        value="Your session",
        inline=True,
        label="Data to fit",
    )
    fit_model = mo.ui.dropdown(
        {
            "Model 6: learning from wins and losses, changing caution": "model6",
            "Simple: one learning rate, fixed caution": "simple",
        },
        value="Model 6: learning from wins and losses, changing caution",
        label="Model",
    )
    fit_settings = mo.ui.dictionary(
        {
            "draws": mo.ui.number(100, 2000, 100, 300, label="Posterior draws"),
            "tune": mo.ui.number(100, 2000, 100, 300, label="Warm-up draws"),
            "chains": mo.ui.number(2, 4, 1, 4, label="Chains"),
        }
    )
    run_fit = mo.ui.run_button(label="Fit the model", kind="success")
    return fit_model, fit_settings, fit_source, run_fit


@app.cell
def _(
    fit_model, fit_settings, fit_source, get_sim, human_df, mo, pa, run_fit, step_header
):
    from experiments.notebook_ui import fit_source_note

    _sim = get_sim()
    _data = (
        human_df
        if fit_source.value == "Your session"
        else (None if _sim is None else _sim["df"])
    )
    _count = 0 if _data is None else len(_data)
    _usable = len(pa.fit_rows(_data)) if _count else 0
    mo.vstack(
        [
            step_header(
                "Fit",
                "How do gains and losses change the next decision? HSSM uses choices and response times to estimate learning and caution.",
                "fit",
            ),
            mo.hstack(
                [fit_source, fit_model], justify="start", align="end", gap=2, wrap=True
            ),
            fit_source_note(fit_source.value, _count, usable=_usable),
            mo.accordion(
                {"Sampler settings": fit_settings.hstack(justify="start", gap=1)}
            ),
            run_fit,
        ],
        gap=0.8,
    )
    return


@app.cell
def _(
    PSTLearner,
    fit_diagnostics,
    fit_model,
    fit_pst,
    fit_settings,
    fit_source,
    get_sim,
    human_df,
    mo,
    note,
    pa,
    run_fit,
    set_fit,
):
    import html as _html

    mo.stop(not run_fit.value)
    set_fit(None)
    _sim = get_sim()
    _data = (
        human_df
        if fit_source.value == "Your session"
        else (None if _sim is None else _sim["df"])
    )
    mo.stop(
        _data is None or _data.empty,
        note(
            "Play a session or simulate participants, then select that source above.",
            kind="warn",
        ),
    )
    _learner = (
        PSTLearner()
        if fit_model.value == "model6"
        else PSTLearner(dual_learning_rates=False, boundary="fixed")
    )
    _table, _info = pa.fit_table(_data)
    _settings = {name: int(value) for name, value in fit_settings.value.items()}
    try:
        with mo.status.spinner(
            title="Fitting HSSM's built-in DDM LAN…",
            subtitle=f"{len(_table)} choices; usually one to several minutes",
        ):
            _fit = fit_pst(_table, learner=_learner, seed=0, **_settings)
    except Exception as _error:  # noqa: BLE001 — display the sampler error inside the app
        mo.stop(
            True,
            note(_html.escape(str(_error)), kind="danger", label="The fit failed:"),
        )
    _truth = None
    if fit_source.value == "Simulated participants" and fit_model.value == "model6":
        _truth = _sim["players"][0] if _sim["n"] == 1 else _sim["theta"]
    set_fit(
        {
            "fit": _fit,
            "data": _data.copy(),
            "variant": fit_model.value,
            "rows": pa.fit_rows(_data),
            "info": _info,
            "source": fit_source.value,
            "truth": _truth,
            "spread": None if _sim is None else _sim["spread"],
            "near_ceiling": pa.near_ceiling(_data),
            "diagnostics": fit_diagnostics(_fit),
        }
    )
    return


@app.cell
def _(
    fit_model,
    fit_source,
    get_fit,
    get_sim,
    human_df,
    mo,
    note,
    posterior_html,
    step_header,
    tiles,
):
    from experiments.pst_demo.report import render_pst_check

    _sim = get_sim()
    _data = (
        human_df
        if fit_source.value == "Your session"
        else (None if _sim is None else _sim["df"])
    )
    mo.vstack(
        [
            step_header(
                "Check",
                "Compare the model’s predictions with the learning choices used to fit it.",
                "check",
            ),
            render_pst_check(
                get_fit(),
                fit_source.value,
                fit_model.value,
                _data,
                note=note,
                posterior_html=posterior_html,
                tiles=tiles,
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
