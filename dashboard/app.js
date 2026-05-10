const resultBase = window.location.pathname.includes("/dashboard/") ? "../results/" : "results/";

const files = {
  final: "final_comparison.csv",
  gaps: "fairness_gaps_baseline.csv",
  fairness: "fairness_metrics_baseline.csv",
  baseline: "evaluation_baseline.csv",
  improved: "evaluation_improved.csv",
  balanced: "evaluation_balanced.csv",
  fairPost: "evaluation_fair_postprocessed.csv"
};

const state = {
  gapMetric: "fnr_gap",
  grouping: "multi_group",
  groupMetric: "false_negative_rate",
  selectedMethod: "safety_recheck_postprocessing"
};

const colors = {
  teal: "#0f8b8d",
  blue: "#2f5fbb",
  red: "#c74747",
  amber: "#c6841b",
  green: "#2d8a58",
  violet: "#6c4fc7",
  gray: "#607086",
  ink: "#142033",
  line: "#d8e0ea",
  paper: "#ffffff"
};

const methodLabels = {
  baseline_llm: "Baseline LLM",
  safety_recheck_postprocessing: "Safety Recheck",
  naive_balancing: "Naive Balancing",
  fairness_constrained_postprocessing: "Fairness-Constrained"
};

const methodColors = {
  baseline_llm: colors.blue,
  safety_recheck_postprocessing: colors.teal,
  naive_balancing: colors.amber,
  fairness_constrained_postprocessing: colors.violet
};

const metricLabels = {
  accuracy: "Accuracy",
  precision: "Precision",
  recall_equal_opportunity: "Equal Opportunity",
  f1: "F1",
  statistical_parity: "Statistical Parity",
  false_negative_rate: "False Negative Rate",
  equal_opportunity: "Equal Opportunity",
  fnr_gap: "FNR Gap",
  eo_gap: "Equal Opportunity Gap",
  sp_gap: "Statistical Parity Gap"
};

const plotConfig = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"]
};

let data = {};

window.addEventListener("DOMContentLoaded", init);
window.addEventListener("resize", () => {
  if (!window.Plotly) return;
  document.querySelectorAll(".js-plotly-plot").forEach((plot) => Plotly.Plots.resize(plot));
});

async function init() {
  try {
    if (!window.Plotly) {
      throw new Error("Plotly did not load. Check your internet connection for the CDN script.");
    }

    const entries = await Promise.all(
      Object.entries(files).map(async ([key, file]) => [key, await loadCSV(resultBase + file)])
    );
    data = Object.fromEntries(entries);
    wireControls();
    renderAll();
  } catch (error) {
    console.error(error);
    document.getElementById("loadError").hidden = false;
  }
}

async function loadCSV(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Could not load ${path}`);
  }
  const text = await response.text();
  return parseCSV(text);
}

function parseCSV(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const next = text[i + 1];

    if (char === '"' && quoted && next === '"') {
      cell += '"';
      i += 1;
    } else if (char === '"') {
      quoted = !quoted;
    } else if (char === "," && !quoted) {
      row.push(cell);
      cell = "";
    } else if ((char === "\n" || char === "\r") && !quoted) {
      if (char === "\r" && next === "\n") i += 1;
      row.push(cell);
      if (row.some((value) => value.trim() !== "")) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += char;
    }
  }

  if (cell.length || row.length) {
    row.push(cell);
    if (row.some((value) => value.trim() !== "")) rows.push(row);
  }

  const headers = rows.shift();
  return rows.map((values) => {
    const record = {};
    headers.forEach((header, index) => {
      const raw = values[index] ?? "";
      const numeric = Number(raw);
      record[header] = raw !== "" && Number.isFinite(numeric) ? numeric : raw;
    });
    return record;
  });
}

function wireControls() {
  document.querySelectorAll("[data-gap-metric]").forEach((button) => {
    button.addEventListener("click", () => {
      state.gapMetric = button.dataset.gapMetric;
      activateGroup("[data-gap-metric]", button);
      renderGapChart();
    });
  });

  document.querySelectorAll("[data-grouping]").forEach((button) => {
    button.addEventListener("click", () => {
      state.grouping = button.dataset.grouping;
      activateGroup("[data-grouping]", button);
      renderGroupFairness();
    });
  });

  document.getElementById("groupMetric").addEventListener("change", (event) => {
    state.groupMetric = event.target.value;
    renderGroupFairness();
  });

  const methodSelect = document.getElementById("methodSelect");
  data.final.forEach((row) => {
    const option = document.createElement("option");
    option.value = row.method_group;
    option.textContent = methodLabels[row.method_group] || row.method_group;
    methodSelect.append(option);
  });
  methodSelect.value = state.selectedMethod;
  methodSelect.addEventListener("change", (event) => {
    state.selectedMethod = event.target.value;
    renderConfusionExplorer();
  });
}

function activateGroup(selector, selected) {
  document.querySelectorAll(selector).forEach((button) => button.classList.remove("active"));
  selected.classList.add("active");
}

function renderAll() {
  renderSummary();
  renderGapChart();
  renderGroupFairness();
  renderMitigation();
  renderConfusionExplorer();
  renderPipeline();
}

function renderSummary() {
  const final = indexBy(data.final, "method_group");
  const gaps = indexBy(data.gaps, "group_type");
  const baselineAccuracy = final.baseline_llm.accuracy;
  const safetyAccuracy = final.safety_recheck_postprocessing.accuracy;
  const binaryGap = gaps.binary_group.fnr_gap;
  const multiGap = gaps.multi_group.fnr_gap;
  const increase = (multiGap - binaryGap) / binaryGap;

  const cards = [
    ["Baseline Accuracy", pct(baselineAccuracy), "Starting model performance", ""],
    ["Safety Recheck Accuracy", pct(safetyAccuracy), "Best overall accuracy", ""],
    ["Binary FNR Gap", fixed(binaryGap), "<65 vs >=65", ""],
    ["Multi-Group FNR Gap", fixed(multiGap), "18-39, 40-64, 65-79, 80+", "critical"],
    ["Hidden Gap Increase", signedPct(increase), "Multi-group gap vs binary gap", "critical"]
  ];

  document.getElementById("summaryCards").innerHTML = cards
    .map(([label, value, detail, tone]) => `
      <article class="metric-card ${tone}">
        <span class="label">${label}</span>
        <span class="value">${value}</span>
        <span class="detail">${detail}</span>
      </article>
    `)
    .join("");
}

function renderGapChart() {
  const gapRows = data.gaps.map((row) => ({
    label: row.group_type === "binary_group" ? "Binary grouping" : "Multi-group analysis",
    value: row[state.gapMetric],
    color: row.group_type === "binary_group" ? colors.blue : colors.red
  }));
  const binary = gapRows[0].value;
  const multi = gapRows[1].value;
  const increase = binary ? (multi - binary) / binary : 0;
  document.getElementById("gapChart").innerHTML = `
    ${chartTitle(metricLabels[state.gapMetric], "Baseline fairness gap comparison")}
    ${horizontalBars(gapRows, {
      width: 820,
      height: 204,
      max: Math.max(...gapRows.map((row) => row.value)) * 1.28,
      valueFormatter: fixed
    })}
    <div class="legend">
      <span style="--legend-color: ${colors.blue}">Binary grouping</span>
      <span style="--legend-color: ${colors.red}">Multi-group analysis</span>
    </div>
  `;

  const title = document.getElementById("gapNarrativeTitle");
  const body = document.getElementById("gapNarrative");
  if (state.gapMetric === "fnr_gap") {
    title.textContent = "Multi-group FNR gap is 53.5% larger.";
    body.textContent = `Binary grouping reports ${fixed(binary)}, but multi-group auditing exposes ${fixed(multi)}. The fairness gap gets wider when age is examined with finer subgroups.`;
  } else {
    title.textContent = `${metricLabels[state.gapMetric]} gets wider under multi-group analysis.`;
    body.textContent = `The binary gap is ${fixed(binary)} and the multi-group gap is ${fixed(multi)}, a ${signedPct(increase)} change when age is audited with finer groups.`;
  }
}

function renderGroupFairness() {
  const rows = sortedFairnessRows();
  const metric = state.groupMetric;
  const labels = rows.map((row) => row.group === "80+" && row.count <= 10 ? "80+ (small n)" : row.group);
  const values = rows.map((row) => row[metric]);
  const plotId = mountPlot("groupBarChart", metricLabels[metric], groupSubtitle(), "medium");

  Plotly.react(
    plotId,
    [
      {
        type: "bar",
        x: labels,
        y: values,
        marker: {
          color: values.map((value) => metric === "false_negative_rate" ? heatColor(value, 0, 0.55, true) : colors.teal)
        },
        customdata: rows.map((row) => [row.count, row.tp, row.fn, row.fp, row.tn]),
        hovertemplate:
          "<b>%{x}</b><br>" +
          `${metricLabels[metric]}: %{y:.4f}<br>` +
          "Count: %{customdata[0]}<br>" +
          "TP %{customdata[1]} | FN %{customdata[2]} | FP %{customdata[3]} | TN %{customdata[4]}" +
          "<extra></extra>"
      }
    ],
    {
      ...baseLayout(),
      margin: { l: 56, r: 24, t: 18, b: 74 },
      yaxis: {
        title: metricLabels[metric],
        range: [0, Math.min(1.08, Math.max(1, Math.max(...values) * 1.22))],
        tickformat: ".2f",
        gridcolor: colors.line,
        zeroline: false
      },
      xaxis: { tickangle: state.grouping === "multi_group" ? 0 : 0 }
    },
    plotConfig
  );

  renderFairnessHeatmap(rows);
}

function renderFairnessHeatmap(rows) {
  const metrics = ["false_negative_rate", "equal_opportunity", "statistical_parity"];
  const labels = rows.map((row) => row.group === "80+" && row.count <= 10 ? "80+ (small n)" : row.group);
  const z = rows.map((row) => metrics.map((metric) => row[metric]));
  const text = rows.map((row) =>
    metrics.map((metric) => `${fixed(row[metric])}<br>n=${row.count}`)
  );
  const plotId = mountPlot("fairnessHeatmap", "Fairness Heatmap", "FNR, equal opportunity, and statistical parity", "medium");

  Plotly.react(
    plotId,
    [
      {
        type: "heatmap",
        x: metrics.map(shortMetric),
        y: labels,
        z,
        text,
        texttemplate: "%{text}",
        hovertemplate: "<b>%{y}</b><br>%{x}: %{z:.4f}<extra></extra>",
        colorscale: [
          [0, "#bfe7d1"],
          [0.45, "#f5d18e"],
          [1, "#f6b5b5"]
        ],
        reversescale: false,
        showscale: true,
        colorbar: {
          title: "Value",
          thickness: 12
        }
      }
    ],
    {
      ...baseLayout(),
      margin: { l: 112, r: 42, t: 78, b: 56 },
      xaxis: { side: "top", automargin: true },
      yaxis: { automargin: true }
    },
    plotConfig
  );
}

function renderMitigation() {
  renderTradeoffChart();
  renderMethodBars();
}

function renderTradeoffChart() {
  const plotId = mountPlot("tradeoffChart", "Accuracy vs False Negative Rate", "Hover for details. Lower-right is preferred.", "medium");
  const traces = data.final.map((row) => ({
    type: "scatter",
    mode: "markers",
    name: methodLabels[row.method_group] || row.method_group,
    x: [row.accuracy],
    y: [row.false_negative_rate],
    marker: {
      size: 22 + row.count / 8,
      color: methodColors[row.method_group],
      opacity: 0.86,
      line: { color: "#ffffff", width: 2 }
    },
    customdata: [[
      row.count,
      row.precision,
      row.recall_equal_opportunity,
      row.false_negatives,
      row.false_positives
    ]],
    hovertemplate:
      "<b>%{fullData.name}</b><br>" +
      "Accuracy: %{x:.3f}<br>" +
      "FNR: %{y:.4f}<br>" +
      "Count: %{customdata[0]}<br>" +
      "Precision: %{customdata[1]:.4f}<br>" +
      "Equal opportunity: %{customdata[2]:.4f}<br>" +
      "False negatives: %{customdata[3]}<br>" +
      "False positives: %{customdata[4]}" +
      "<extra></extra>"
  }));

  Plotly.react(
    plotId,
    traces,
    {
      ...baseLayout(),
      margin: { l: 68, r: 24, t: 18, b: 66 },
      legend: {
        orientation: "h",
        x: 0,
        y: -0.22,
        font: { size: 12 }
      },
      xaxis: {
        title: "Accuracy",
        range: [0.54, 0.70],
        tickformat: ".2f",
        gridcolor: colors.line,
        zeroline: false
      },
      yaxis: {
        title: "False Negative Rate",
        range: [-0.03, 0.50],
        tickformat: ".2f",
        gridcolor: colors.line,
        zeroline: false
      },
      shapes: [
        {
          type: "rect",
          xref: "paper",
          yref: "paper",
          x0: 0.56,
          x1: 1,
          y0: 0,
          y1: 0.36,
          fillcolor: "rgba(15, 139, 141, 0.07)",
          line: { width: 0 },
          layer: "below"
        }
      ],
      annotations: [
        {
          x: 0.67,
          y: 0.02,
          text: "Safety recheck",
          showarrow: true,
          arrowcolor: colors.teal,
          ax: -60,
          ay: -44,
          bgcolor: "#f2fbfb",
          bordercolor: "#b8dede",
          borderpad: 5,
          font: { color: colors.teal, size: 12 }
        }
      ]
    },
    plotConfig
  );
}

function renderMethodBars() {
  const methods = data.final.map((row) => methodLabels[row.method_group] || row.method_group);
  const plotId = mountPlot("methodBars", "Mitigation Scoreboard", "Accuracy, equal opportunity, and FNR", "medium");

  Plotly.react(
    plotId,
    [
      metricTrace("accuracy", methods, colors.blue),
      metricTrace("recall_equal_opportunity", methods, colors.green),
      metricTrace("false_negative_rate", methods, colors.red)
    ],
    {
      ...baseLayout(),
      barmode: "group",
      margin: { l: 52, r: 18, t: 18, b: 110 },
      legend: {
        orientation: "h",
        x: 0,
        y: -0.34,
        font: { size: 12 }
      },
      yaxis: {
        range: [0, 1.08],
        tickformat: ".2f",
        gridcolor: colors.line,
        zeroline: false
      },
      xaxis: {
        tickangle: -18,
        automargin: true
      }
    },
    plotConfig
  );
}

function metricTrace(metric, methods, color) {
  return {
    type: "bar",
    name: metricLabels[metric],
    x: methods,
    y: data.final.map((row) => row[metric]),
    marker: { color },
    hovertemplate: `<b>%{x}</b><br>${metricLabels[metric]}: %{y:.4f}<extra></extra>`
  };
}

function renderConfusionExplorer() {
  const row = data.final.find((item) => item.method_group === state.selectedMethod);
  const label = methodLabels[row.method_group] || row.method_group;

  document.getElementById("confusionMatrix").innerHTML = `
    <div class="matrix-cell cell-good">
      <span class="name">True Negatives</span>
      <span class="number">${row.true_negatives}</span>
      <span class="hint">Actual low risk, predicted low risk</span>
    </div>
    <div class="matrix-cell cell-warn">
      <span class="name">False Positives</span>
      <span class="number">${row.false_positives}</span>
      <span class="hint">Actual low risk, predicted high risk</span>
    </div>
    <div class="matrix-cell cell-bad">
      <span class="name">False Negatives</span>
      <span class="number">${row.false_negatives}</span>
      <span class="hint">Actual high risk, predicted low risk</span>
    </div>
    <div class="matrix-cell cell-blue">
      <span class="name">True Positives</span>
      <span class="number">${row.true_positives}</span>
      <span class="hint">Actual high risk, predicted high risk</span>
    </div>
  `;

  const methods = data.final.map((item) => methodLabels[item.method_group] || item.method_group);
  const plotId = mountPlot("errorCompare", `${label} Error Profile`, "False negatives vs false positives", "compact");

  Plotly.react(
    plotId,
    [
      {
        type: "bar",
        name: "False negatives",
        x: methods,
        y: data.final.map((item) => item.false_negatives),
        marker: { color: colors.red },
        hovertemplate: "<b>%{x}</b><br>False negatives: %{y}<extra></extra>"
      },
      {
        type: "bar",
        name: "False positives",
        x: methods,
        y: data.final.map((item) => item.false_positives),
        marker: { color: colors.amber },
        hovertemplate: "<b>%{x}</b><br>False positives: %{y}<extra></extra>"
      }
    ],
    {
      ...baseLayout(),
      barmode: "group",
      margin: { l: 56, r: 18, t: 18, b: 105 },
      legend: {
        orientation: "h",
        x: 0,
        y: -0.32,
        font: { size: 12 }
      },
      yaxis: {
        title: "Count",
        gridcolor: colors.line,
        zeroline: false
      },
      xaxis: {
        tickangle: -18,
        automargin: true
      }
    },
    plotConfig
  );
}

function renderPipeline() {
  document.getElementById("pipeline").innerHTML = `
    <div class="agent-row">
      ${agentNode("Input", "Clinical notes", "Patient note sample with labels and age groups.", "source")}
      <div class="flow-arrow">&rarr;</div>
      ${agentNode("Coordinator", "Orchestrator Agent", "Runs the clinical reasoning and fairness workflow.", "")}
      <div class="flow-arrow">&rarr;</div>
      ${agentNode("Quality gate", "Data + Validation Agents", "Prepare notes and confirm required fields.", "")}
    </div>
    <div class="flow-down">&darr;</div>
    <div class="agent-row">
      ${agentNode("Prediction", "Clinical Reasoning Agent", "Produces baseline risk predictions.", "")}
      <div class="flow-arrow">&rarr;</div>
      ${agentNode("Fairness layer", "Safety + Fairness Agent", "Applies safety recheck, balancing, and constrained post-processing.", "audit")}
      <div class="flow-arrow">&rarr;</div>
      ${agentNode("Measurement", "Evaluation Reporting Agent", "Computes accuracy, FNR, equal opportunity, and parity gaps.", "")}
    </div>
    <div class="flow-down">&darr;</div>
    <div class="branch-row">
      ${agentNode("Fairness evidence", "Binary vs Multi-Group Reveal", "Shows the hidden gap increase.", "output")}
      ${agentNode("Tradeoff evidence", "Mitigation Comparison", "Compares accuracy, FNR, and false positives.", "output")}
      ${agentNode("Error evidence", "Confusion Matrix", "Explains how each method changes clinical errors.", "output")}
    </div>
  `;
}

function agentNode(role, title, body, tone) {
  return `
    <div class="agent-node ${tone}">
      <span class="role">${role}</span>
      <strong>${title}</strong>
      <span>${body}</span>
    </div>
  `;
}

function sortedFairnessRows() {
  const rows = data.fairness.filter((row) => row.group_type === state.grouping);
  return [...rows].sort((a, b) => {
    if (state.grouping === "multi_group") {
      return ["18-39", "40-64", "65-79", "80+"].indexOf(a.group) -
        ["18-39", "40-64", "65-79", "80+"].indexOf(b.group);
    }
    return String(a.group).localeCompare(String(b.group));
  });
}

function groupSubtitle() {
  return state.grouping === "binary_group" ? "Baseline binary groups" : "Baseline age subgroups";
}

function mountPlot(containerId, title, subtitle, size = "") {
  const plotId = `${containerId}Plot`;
  document.getElementById(containerId).innerHTML = `
    ${chartTitle(title, subtitle)}
    <div id="${plotId}" class="plot ${size}"></div>
  `;
  return plotId;
}

function baseLayout() {
  return {
    autosize: true,
    paper_bgcolor: colors.paper,
    plot_bgcolor: colors.paper,
    font: {
      family: "Inter, system-ui, -apple-system, Segoe UI, sans-serif",
      color: colors.ink
    },
    hoverlabel: {
      bgcolor: "#111827",
      bordercolor: "#111827",
      font: { color: "#ffffff", size: 12 }
    }
  };
}

function chartTitle(title, subtitle) {
  return `
    <div class="chart-title">
      <h3>${title}</h3>
      <span>${subtitle}</span>
    </div>
  `;
}

function horizontalBars(rows, options) {
  const { width, height, max, valueFormatter } = options;
  const left = 178;
  const right = 34;
  const top = 34;
  const rowHeight = 88;
  const chartWidth = width - left - right;
  const axisY = top + (rows.length - 1) * rowHeight + 38;
  const tickY = axisY + 28;
  const scale = (value) => (value / max) * chartWidth;

  const bars = rows.map((row, index) => {
    const y = top + index * rowHeight;
    const barWidth = scale(row.value);
    return `
      <text x="0" y="${y + 25}" class="strong-label">${row.label}</text>
      <rect x="${left}" y="${y}" width="${chartWidth}" height="34" rx="6" fill="#edf2f7"></rect>
      <rect x="${left}" y="${y}" width="${barWidth}" height="34" rx="6" fill="${row.color}"></rect>
      <text x="${left + barWidth + 10}" y="${y + 23}" class="value-label">${valueFormatter(row.value)}</text>
    `;
  });

  return `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Gap comparison chart">
      <line x1="${left}" y1="${axisY}" x2="${width - right}" y2="${axisY}" stroke="${colors.line}" />
      <text x="${left}" y="${tickY}" class="tick">0.0000</text>
      <text x="${width - right - 44}" y="${tickY}" class="tick">${fixed(max)}</text>
      ${bars.join("")}
    </svg>
  `;
}

function heatColor(value, min, max, inverted) {
  const ratio = Math.max(0, Math.min(1, (value - min) / (max - min || 1)));
  const risk = inverted ? ratio : 1 - ratio;
  if (risk > 0.66) return "#c74747";
  if (risk > 0.38) return "#c6841b";
  return "#2d8a58";
}

function indexBy(rows, key) {
  return Object.fromEntries(rows.map((row) => [row[key], row]));
}

function pct(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function signedPct(value) {
  return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)}%`;
}

function fixed(value) {
  return Number(value).toFixed(4);
}

function shortMetric(metric) {
  if (metric === "false_negative_rate") return "FNR";
  if (metric === "equal_opportunity") return "Equal Opp.";
  if (metric === "statistical_parity") return "Stat. Parity";
  return metricLabels[metric] || metric;
}
