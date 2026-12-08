/* global Chart, ChartDataLabels */
// Multi-page: index.html draws the comparison; chi-tiet-<model>.html draws one model.

const DATA = JSON.parse(document.getElementById('report-data').textContent);
Chart.register(ChartDataLabels);

const charts = new Map();
const dark = () => matchMedia('(prefers-color-scheme: dark)').matches;

function theme() {
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return {
    a: css('--series-a'), soft: css('--series-a-soft'), b: css('--series-b'),
    ink: css('--ink'), muted: css('--muted'), line: css('--line'), panel: css('--panel'),
  };
}

const rgba = (hex, alpha) => {
  const v = hex.replace('#', '');
  const n = parseInt(v.length === 3 ? v.split('').map((c) => c + c).join('') : v, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
};

const baseScales = (t) => ({
  x: {
    min: 0, max: 100,
    grid: { color: t.line },
    ticks: { color: t.muted, font: { family: 'IBM Plex Mono', size: 10 } },
  },
  y: {
    grid: { display: false },
    ticks: { color: t.muted, font: { family: 'IBM Plex Sans', size: 11, weight: '400' } },
  },
});

function lineChart(canvas, encoders, allPoints, stage, metric) {
  const points = allPoints?.[`${stage}-${metric}`] || [];
  const order = DATA.order || [];
  const t = theme();
  const encColors = ['--enc-1', '--enc-2', '--enc-3', '--enc-4', '--enc-5'].map((name) =>
    getComputedStyle(document.documentElement).getPropertyValue(name).trim());
  const colorOf = (encoder) => {
    const index = (DATA.encoders || []).indexOf(encoder);
    return encColors[(index < 0 ? 0 : index) % encColors.length];
  };
  const value = (encoder, scenario) => {
    const hit = points.find((p) => p.x === encoder && p.y === scenario);
    return hit ? hit.v : null;
  };
  return new Chart(canvas, {
    type: 'line',
    data: {
      labels: order,
      datasets: encoders.map((encoder, index) => ({
        label: encoder,
        data: order.map((scenario) => value(encoder, scenario)),
        borderColor: colorOf(encoder),
        backgroundColor: colorOf(encoder),
        borderWidth: 2, tension: 0.25, spanGaps: true,
        pointRadius: 3.5, pointHoverRadius: 6,
        pointBorderColor: t.panel, pointBorderWidth: 1.5,
      })),
    },
    options: {
      animation: false, responsive: true, maintainAspectRatio: false,
      layout: { padding: { left: 8, right: 12, top: 8 } },
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: t.muted, autoSkip: false, maxRotation: 45, minRotation: 45,
                   font: { family: 'IBM Plex Mono', size: 9.5 } },
        },
        y: {
          min: 0, max: 100,
          grid: { color: t.line },
          ticks: { color: t.muted, font: { family: 'IBM Plex Mono', size: 10 } },
        },
      },
      plugins: {
        legend: { labels: { color: t.muted, boxWidth: 10, font: { size: 11 } } },
        datalabels: { display: false },
        tooltip: {
          callbacks: {
            label: (item) => `${item.dataset.label}: ${item.parsed.y == null ? '—' : item.parsed.y.toFixed(2)}`,
          },
        },
      },
    },
  });
}

function scenarioChart(canvas, encoderKey, stage, metric) {
  const rows = DATA.scenarios[encoderKey]?.[`${stage}-${metric}`] || [];
  const t = theme();
  return new Chart(canvas, {
    type: 'bar',
    data: {
      labels: rows.map((r) => r.scenario),
      datasets: [{
        label: 'reranking',
        data: rows.map((r) => r.value),
        backgroundColor: t.b, barThickness: 10, borderRadius: 3, borderSkipped: false,
        datalabels: {
          anchor: 'end', align: 'right', offset: 4, clamp: true,
          color: t.ink, font: { family: 'IBM Plex Mono', size: 10 },
          formatter: (value, ctx) => {
            const row = rows[ctx.dataIndex];
            return value.toFixed(2) + (row.failures ? ` ×${row.failures}` : '');
          },
        },
      }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false, animation: false,
      layout: { padding: { right: 44, left: 8 } },
      scales: { ...baseScales(t),
        y: { grid: { display: false },
             ticks: { color: t.muted, font: { family: 'IBM Plex Mono', size: 9.5 } } } },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const row = rows[ctx.dataIndex];
              return `reranking: ${row.value.toFixed(2)}` + (row.failures ? ` · ${row.failures} lỗi re-rank` : '');
            },
          },
        },
      },
    },
  });
}

function factoryFor(id) {
  const match = id.match(/^sc-(.+)-([15])$/);
  return match ? (c) => scenarioChart(c, match[1], match[2]) : null;
}

function ensure(canvasId) {
  if (charts.has(canvasId)) return;
  const canvas = document.getElementById(canvasId);
  if (!canvas || !canvas.offsetParent) return;
  const factory = factoryFor(canvasId);
  if (factory) charts.set(canvasId, factory(canvas));
}

function ensurePanel(panel) {
  if (!panel) return;
  panel.querySelectorAll('canvas').forEach((canvas) => {
    if (!canvas.closest('figure[hidden]')) ensure(canvas.id);
  });
}

// Index page: comparison charts, switched by stage x metric.
const overviewSeg = document.querySelector('#panel-overview .seg');
const overviewDatasetPicker = document.getElementById('overview-dataset-picker');
function redrawOverview() {
  const button = overviewSeg && overviewSeg.querySelector('button.on');
  if (!button) return;
  const dataset = overviewDatasetPicker?.value || 'all';
  document.querySelectorAll('[data-overview-dataset]').forEach((figure) => {
    figure.hidden = dataset !== 'all' && figure.dataset.overviewDataset !== dataset;
  });
  const targets = [];
  if (dataset === 'all' && DATA.summary_group) {
    targets.push({ id: 'pts-all', encoders: DATA.encoders || [], points: DATA.summary_group.points });
  }
  for (const group of DATA.groups || []) {
    if (dataset !== 'all' && group.key !== dataset) continue;
    targets.push({ id: `pts-${group.key}`, encoders: group.encoders, points: group.points });
  }
  for (const key of Array.from(charts.keys())) {
    if (key.startsWith('pts')) { charts.get(key).destroy(); charts.delete(key); }
  }
  for (const target of targets) {
    const canvas = document.getElementById(target.id);
    if (canvas) {
      charts.set(target.id, lineChart(canvas, target.encoders, target.points,
                                      button.dataset.stage, button.dataset.metric));
    }
  }
}
if (overviewSeg) {
  for (const button of overviewSeg.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      for (const other of overviewSeg.querySelectorAll('button')) {
        other.classList.toggle('on', other === button);
      }
      redrawOverview();
    });
  }
  redrawOverview();
}
if (overviewDatasetPicker) overviewDatasetPicker.addEventListener('change', redrawOverview);

// Details page: one section per model, the picker switches between them.
const datasetPicker = document.getElementById('dataset-picker');
const picker = document.getElementById('model-picker');
const sections = Array.from(document.querySelectorAll('.model-section'));
const modelOptions = picker ? Array.from(picker.options) : [];

function drawSection(section, stage, metric) {
  if (!section) return;
  const key = section.dataset.encoder;
  for (const id of Array.from(charts.keys())) {
    if (id.startsWith(`sc-${key}-`)) { charts.get(id).destroy(); charts.delete(id); }
  }
  const canvas = document.getElementById(`sc-${key}-${stage}-${metric}`);
  if (canvas && canvas.offsetParent) {
    charts.set(canvas.id, scenarioChart(canvas, key, stage, metric));
  }
}

function showSection(key) {
  for (const section of sections) section.hidden = section.dataset.encoder !== key;
  const section = sections.find((item) => item.dataset.encoder === key);
  const seg = section && section.querySelector('.seg');
  const active = seg && seg.querySelector('button.on');
  drawSection(section, active ? active.dataset.stage : 'e2e',
              active ? active.dataset.metric : '1');
  if (history.replaceState) history.replaceState(null, '', '#' + key);
}

function syncModelPicker(dataset, preferred) {
  if (!picker) return null;
  const options = modelOptions.filter((option) => option.dataset.dataset === dataset);
  picker.replaceChildren(...options.map((option) => option.cloneNode(true)));
  const key = options.some((option) => option.value === preferred)
    ? preferred : options[0]?.value;
  if (key) picker.value = key;
  return key;
}

for (const seg of document.querySelectorAll('.model-section .seg')) {
  const section = seg.closest('.model-section');
  for (const button of seg.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      for (const other of seg.querySelectorAll('button')) {
        other.classList.toggle('on', other === button);
      }
      for (const figure of section.querySelectorAll('figure[data-metric]')) {
        figure.hidden = figure.dataset.metric !== button.dataset.metric
          || figure.dataset.stage !== button.dataset.stage;
      }
      drawSection(section, button.dataset.stage, button.dataset.metric);
    });
  }
}

if (picker) picker.addEventListener('change', () => showSection(picker.value));
if (sections.length) {
  const wanted = decodeURIComponent(location.hash.slice(1));
  const wantedSection = sections.find((section) => section.dataset.encoder === wanted);
  const dataset = wantedSection?.dataset.dataset || datasetPicker?.value || sections[0].dataset.dataset;
  if (datasetPicker) datasetPicker.value = dataset;
  const key = syncModelPicker(dataset, wantedSection?.dataset.encoder);
  showSection(key || sections[0].dataset.encoder);
}

if (datasetPicker) {
  datasetPicker.addEventListener('change', () => {
    const key = syncModelPicker(datasetPicker.value, null);
    showSection(key);
  });
}

// Redraw on colour-scheme change.
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  for (const chart of charts.values()) chart.destroy();
  charts.clear();
  redrawOverview();
});
