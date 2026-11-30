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
  const rows = order.map((scenario) => {
    const values = encoders
      .map((encoder) => points.find((p) => p.x === encoder && p.y === scenario)?.v)
      .filter((v) => typeof v === 'number');
    return { y: scenario, min: Math.min(...values), max: Math.max(...values), values };
  }).filter((row) => row.values.length);
  const span = {
    type: 'bar',
    label: 'khoảng điểm',
    data: rows.map((row) => ({ x: [row.min, row.max], y: row.y })),
    backgroundColor: rgba(t.a, 0.18),
    barThickness: 4, borderRadius: 2, borderSkipped: false,
    datalabels: { display: false },
  };
  return new Chart(canvas, {
    data: {
      datasets: [
        span,
        ...encoders.map((encoder) => ({
          type: 'scatter',
          label: encoder,
          data: points
            .filter((p) => p.x === encoder)
            .map((p) => ({ x: p.v, y: p.y })),
          pointRadius: 5, pointHoverRadius: 7,
          pointBackgroundColor: colorOf(encoder),
          pointBorderColor: t.panel, pointBorderWidth: 1.5,
        })),
      ],
    },
    options: {
      indexAxis: 'y',
      animation: false, responsive: true, maintainAspectRatio: false,
      layout: { padding: { left: 8, right: 20, top: 4 } },
      scales: {
        x: {
          min: 0, max: 100,
          grid: { color: t.line },
          ticks: { color: t.muted, font: { family: 'IBM Plex Mono', size: 10 } },
        },
        y: {
          type: 'category', labels: order, offset: true, reverse: false,
          grid: { display: false },
          ticks: { color: t.muted, font: { family: 'IBM Plex Mono', size: 9.5 } },
        },
      },
      plugins: {
        legend: { labels: { color: t.muted, boxWidth: 10, font: { size: 11 },
          filter: (item) => item.text !== 'khoảng điểm' } },
        datalabels: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => items[0]?.raw?.y || '',
            label: (item) => {
              if (item.dataset.type === 'bar') return null;
              return `${item.dataset.label}: ${item.parsed.x.toFixed(2)}`;
            },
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

// Tabs.
const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

function select(tab, { focus = false } = {}) {
  for (const other of tabs) {
    const active = other === tab;
    other.setAttribute('aria-selected', String(active));
    other.tabIndex = active ? 0 : -1;
  }
  for (const panel of panels) panel.hidden = panel.id !== tab.getAttribute('aria-controls');
  if (focus) tab.focus();
  if (history.replaceState) history.replaceState(null, '', '#' + tab.dataset.tab);
  ensurePanel(document.getElementById(tab.getAttribute('aria-controls')));
}

for (const tab of tabs) {
  tab.tabIndex = tab.getAttribute('aria-selected') === 'true' ? 0 : -1;
  tab.addEventListener('click', () => select(tab));
  tab.addEventListener('keydown', (event) => {
    const i = tabs.indexOf(tab);
    const next =
      event.key === 'ArrowRight' ? tabs[(i + 1) % tabs.length] :
      event.key === 'ArrowLeft' ? tabs[(i - 1 + tabs.length) % tabs.length] :
      event.key === 'Home' ? tabs[0] :
      event.key === 'End' ? tabs[tabs.length - 1] : null;
    if (next) { event.preventDefault(); select(next, { focus: true }); }
  });
}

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

const wanted = decodeURIComponent(location.hash.slice(1));
const fromHash = tabs.find((tab) => tab.dataset.tab === wanted);
if (fromHash) select(fromHash); else ensurePanel(document.getElementById('panel-overview'));
redrawOverview();
