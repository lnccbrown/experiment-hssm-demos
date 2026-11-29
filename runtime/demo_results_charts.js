/** In-iframe Vega-Lite end screen for motion-coherence (Session complete + charts). */
window.JsPsychDemoCharts = (() => {
  const CHART_W = 240;
  const CHART_H = 190;

  function summarizeRows(rows) {
    const bins = {};
    for (const r of rows) {
      const key = String(r.stim_level);
      if (!bins[key]) bins[key] = { correct: 0, n: 0, rt: [] };
      bins[key].n += 1;
      if (r.correct) bins[key].correct += 1;
      const rt = Number(r.rt);
      if (Number.isFinite(rt)) bins[key].rt.push(rt / 1000);
    }
    return Object.entries(bins)
      .map(([level, b]) => {
        const rts = b.rt;
        const sorted = rts.slice().sort((a, c) => a - c);
        const mid = Math.floor(sorted.length / 2);
        const rt_med =
          sorted.length === 0
            ? null
            : sorted.length % 2
              ? sorted[mid]
              : (sorted[mid - 1] + sorted[mid]) / 2;
        return {
          stim_level: parseFloat(level),
          acc: b.correct / b.n,
          rt_mean: rts.length ? rts.reduce((s, v) => s + v, 0) / rts.length : null,
          rt_med,
          n: b.n,
        };
      })
      .sort((a, b) => a.stim_level - b.stim_level);
  }

  function accuracySpec(values) {
    return {
      $schema: "https://vega.github.io/schema/vega-lite/v5.json",
      width: CHART_W,
      height: CHART_H,
      title: "Accuracy by coherence",
      data: { values },
      mark: { type: "bar", cornerRadiusEnd: 4 },
      encoding: {
        x: {
          field: "stim_level",
          type: "quantitative",
          title: "Coherence",
        },
        y: {
          field: "acc",
          type: "quantitative",
          title: "Accuracy",
          scale: { domain: [0, 1] },
        },
        color: { value: "#2c5f8a" },
        tooltip: [
          { field: "stim_level", type: "quantitative", title: "Coherence" },
          { field: "acc", type: "quantitative", title: "Accuracy", format: ".0%" },
          { field: "n", type: "quantitative", title: "Trials" },
        ],
      },
    };
  }

  function rtSpec(values) {
    return {
      $schema: "https://vega.github.io/schema/vega-lite/v5.json",
      width: CHART_W,
      height: CHART_H,
      title: "Mean RT by coherence",
      data: { values },
      mark: { type: "bar", cornerRadiusEnd: 4 },
      encoding: {
        x: {
          field: "stim_level",
          type: "quantitative",
          title: "Coherence",
        },
        y: { field: "rt_mean", type: "quantitative", title: "Mean RT (s)" },
        color: { value: "#475569" },
        tooltip: [
          { field: "stim_level", type: "quantitative", title: "Coherence" },
          { field: "rt_mean", type: "quantitative", title: "Mean RT (s)", format: ".2f" },
          { field: "rt_med", type: "quantitative", title: "Median RT (s)", format: ".2f" },
          { field: "n", type: "quantitative", title: "Trials" },
        ],
      },
    };
  }

  function renderPanelHtml(rows) {
    const trials = rows.filter((r) => r && r.stim_level !== undefined);
    if (!trials.length) {
      return (
        '<div class="coherence-results-stage"><div class="coherence-panel">' +
        "<h2>Session complete</h2>" +
        '<p class="coherence-muted">No motion trials to summarize.</p>' +
        "</div></div>"
      );
    }
    return (
      '<div class="coherence-results-stage"><div class="coherence-panel coherence-results">' +
      "<h2>Session complete</h2>" +
      "<p>Your accuracy and response times by coherence:</p>" +
      '<div class="coherence-results-charts">' +
      '<div id="demo-chart-acc"></div>' +
      '<div id="demo-chart-rt"></div>' +
      "</div>" +
      '<p class="coherence-muted">Scroll down to explore these choices in the notebook, or click ' +
      "<strong>New session</strong> above the window to run again.</p>" +
      "</div></div>"
    );
  }

  async function embedCharts(rows) {
    if (typeof vegaEmbed !== "function") {
      console.warn("vegaEmbed unavailable; cannot render demo charts.");
      return;
    }
    const values = summarizeRows(
      rows.filter((r) => r && r.stim_level !== undefined)
    );
    if (!values.length) return;
    const opts = { actions: false, renderer: "svg" };
    await vegaEmbed("#demo-chart-acc", accuracySpec(values), opts);
    await vegaEmbed("#demo-chart-rt", rtSpec(values), opts);
  }

  function mount(rows) {
    const trials = rows.filter((r) => r && r.stim_level !== undefined);
    const root = document.getElementById("jspsych-target");
    if (!root) return;
    root.innerHTML = renderPanelHtml(trials);
    void embedCharts(trials);
  }

  return { mount, renderPanelHtml, summarizeRows, accuracySpec, rtSpec };
})();
