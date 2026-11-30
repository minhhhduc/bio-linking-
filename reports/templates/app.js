/* global Chart, ChartDataLabels */
// Tabs (roving focus), the acc@1/acc@5 switch, and the two Chart.js views.
// Chart.js and its datalabels plugin arrive from the page's <script> tags.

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
  const encColors = ['--enc-1', '--enc-2', '--enc-3', '--enc-4'].map((name) =>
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

function scenarioChart(canvas, encoderKey, metricKey) {
  const rows = DATA.scenarios[encoderKey]?.[metricKey] || [];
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

// Navigation: "So sánh" and "Chi tiết"; the model picker lives inside Chi tiết.
const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
const overviewButton = document.getElementById('tab-overview');
const detailButton = document.getElementById('tab-detail');
const detailPanel = document.getElementById('panel-detail');
const detailBody = document.getElementById('detail-body');
const picker = document.getElementById('encoder-picker');

function modelPanel(key) {
  return document.getElementById('panel-' + key);
}

function mountModel(key) {
  const panel = modelPanel(key);
  if (!panel || !detailBody) return;
  panel.hidden = false;
  detailBody.replaceChildren(panel);
  ensurePanel(panel);
}

function show(key, { updateHash = true } = {}) {
  const isOverview = key === 'overview';
  const modelKey = isOverview ? null : key;
  for (const panel of panels) panel.hidden = true;
  if (isOverview) {
    document.getElementById('panel-overview').hidden = false;
    if (detailPanel) detailPanel.hidden = true;
  } else if (detailPanel) {
    detailPanel.hidden = false;
    mountModel(modelKey);
  }
  overviewButton.classList.toggle('current', isOverview);
  detailButton.classList.toggle('current', !isOverview);
  if (picker && picker.value !== key && detailPanel && !isOverview) picker.value = key;
  if (updateHash && history.replaceState) history.replaceState(null, '', '#' + key);
  const active = isOverview ? document.getElementById('panel-overview') : detailBody;
  if (active) ensurePanel(active);
}

overviewButton.addEventListener('click', () => show('overview'));
detailButton.addEventListener('click', () => {
  const key = picker ? picker.value : 'overview';
  show(key || 'overview');
});
if (picker) picker.addEventListener('change', () => show(picker.value));

// Metric switch inside an encoder tab.
for (const seg of document.querySelectorAll('.seg')) {
  const panel = seg.closest('.panel');
  for (const button of seg.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      for (const other of seg.querySelectorAll('button')) {
        other.classList.toggle('on', other === button);
      }
      for (const figure of panel.querySelectorAll('figure[data-metric]')) {
        figure.hidden = figure.dataset.metric !== button.dataset.metric;
      }
      ensurePanel(panel);
    });
  }
}

// Overview: one chart, switched between stage x metric.
const overviewSeg = document.querySelector('#panel-overview .seg');
function redrawOverview() {
  const button = overviewSeg && overviewSeg.querySelector('button.on');
  if (!button) return;
  const targets = [];
  if (DATA.summary_group) targets.push({ id: 'pts-all', encoders: DATA.encoders || [], points: DATA.summary_group.points });
  for (const group of DATA.groups || []) {
    targets.push({ id: `pts-${group.key}`, encoders: group.encoders, points: group.points });
  }
  for (const key of Array.from(charts.keys())) {
    if (key.startsWith('pts')) { charts.get(key).destroy(); charts.delete(key); }
  }
  for (const target of targets) {
    const canvas = document.getElementById(target.id);
    if (canvas && canvas.offsetParent) {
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
}

// Redraw when the colour scheme changes.
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  for (const chart of charts.values()) chart.destroy();
  charts.clear();
  const active = panels.find((panel) => !panel.hidden);
  ensurePanel(active);
  if (active && active.id === 'panel-overview') redrawOverview();
});

const initial = decodeURIComponent(location.hash.slice(1)) || 'overview';
show(initial, { updateHash: false });
redrawOverview();
