import pandas as pd
import pytest

from analysis.pst_plots import learning_curve_chart, rt_chart


@pytest.mark.parametrize(
    ("measure", "make_chart"),
    [("p_better", learning_curve_chart), ("rt_mean", rt_chart)],
)
def test_pst_predictions_use_shared_pair_axes_and_keep_missing_bins(
    measure, make_chart
):
    observed = pd.DataFrame(
        {"pair": ["AB", "CD", "EF"], "trials": [5, 5, 5], measure: [0.6, 0.7, 0.8]}
    )
    predicted = observed.assign(low=0.2, high=0.9)
    predicted.loc[2, "trials"] = 15
    chart = make_chart(observed, predicted)
    spec = chart.to_dict(validate=True)
    assert spec["facet"]["column"]["sort"] == ["AB (80/20)", "CD (70/30)", "EF (60/40)"]
    assert spec["resolve"]["scale"] == {"x": "shared", "y": "shared"}
    rows = chart.data.query("pair == 'EF'").set_index("trials")
    assert pd.isna(rows.loc[5, "predicted"]) and pd.isna(rows.loc[15, "observed"])
    marks = spec["spec"]["layer"]
    assert {layer["mark"]["type"] for layer in marks} == {
        "area",
        "rule",
        "point",
        "line",
    }
    assert marks[0]["encoding"]["y"]["field"] == "low"
    assert marks[0]["encoding"]["y2"]["field"] == "high"


def test_pst_hides_predictions_and_recovery_after_data_or_model_change():
    import marimo as mo

    from experiments.pst_demo.report import render_pst_check

    data = pd.DataFrame({"rt": [0.7]})
    source = "Simulated participants"
    state = {
        "source": source,
        "variant": "model6",
        "fit": None,
        "rows": data,
        "info": {"kept": 1},
        "data": data,
    }
    for selection, variant, current in (
        ("Your session", "model6", None),
        (source, "simple", data),
        (source, "model6", data * 2),
    ):
        output = render_pst_check(
            state,
            selection,
            variant,
            current,
            note=lambda message, **_: mo.md(message),
            posterior_html=None,
            tiles=None,
        ).text
        assert source in output and "Refit" in output
        assert "recovery" not in output
