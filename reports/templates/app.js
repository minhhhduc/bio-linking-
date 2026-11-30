/* global Chart, ChartDataLabels */
// Tabs (roving focus), the acc@1/acc@5 switch, and the two Chart.js views.
// Chart.js and its datalabels plugin arrive from the page's <script> tags.

const DATA = JSON.parse(document.getElementById('report-data').textContent);
Chart.register(ChartDataLabels);
if (typeof ChartMatrix !== 'undefined') Chart.register(ChartMatrix);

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

function heatmap(canvas, stage, key) {
  const cells = DATA.heat?.[key]?.[stage] || [];
  const encoders = DATA.encoders || [];
  const order = DATA.order || [];
  const t = theme();
  const strong = dark() ? '#0b0e12' : '#ffffff';
  return new Chart(canvas, {
    type: 'matrix',
    data: {
      datasets: [{
        label: stage,
        data: cells,
        backgroundColor: (ctx) => {
          const v = ctx.raw ? ctx.raw.v : null;
          return typeof v === 'number' ? rgba(t.a, 0.06 + 0.74 * (v / 100)) : 'transparent';
        },
        width: ({ chart }) => ((chart.chartArea?.width || 0) / Math.max(1, encoders.length)) - 4,
        height: ({ chart }) => ((chart.chartArea?.height || 0) / Math.max(1, order.length)) - 3,
      }],
    },
    options: {
      animation: false, responsive: true, maintainAspectRatio: false,
      layout: { padding: 2 },
      scales: {
        x: {
          type: 'category', labels: encoders, offset: true, grid: { display: false },
          ticks: {
            color: t.muted, autoSkip: false, font: { family: 'IBM Plex Sans', size: 10 },
            callback: (value) => {
              const name = encoders[value] ?? value;
              return (DATA.short && DATA.short[name]) || name;
            },
          },
        },
        y: {
          type: 'category', labels: order, offset: true, reverse: false, grid: { display: false },
          ticks: { color: t.muted, font: { family: 'IBM Plex Mono', size: 9.5 } },
        },
      },
      plugins: {
        legend: { display: false },
        datalabels: {
          color: (ctx) => {
            const row = ctx.dataset.data[ctx.dataIndex];
            return row && row.v > 60 ? strong : t.ink;
          },
          font: { family: 'IBM Plex Mono', size: 9.5 },
          formatter: (v) => (typeof v.v === 'number' ? v.v.toFixed(2) : ''),
        },
        tooltip: {
          callbacks: {
            title: (items) => items[0]?.raw?.y || '',
            label: (item) => `${item.raw.x}: ${item.raw.v.toFixed(2)}`,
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
        label: 'E2E',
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
              return `E2E: ${row.value.toFixed(2)}` + (row.failures ? ` · ${row.failures} lỗi re-rank` : '');
            },
          },
        },
      },
    },
  });
}

function factoryFor(id) {
  const heat = id.match(/^hm-(retrieval|e2e)-([15])$/);
  if (heat) return (c) => heatmap(c, heat[1], heat[2]);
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

// Redraw when the colour scheme changes.
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  for (const chart of charts.values()) chart.destroy();
  charts.clear();
  const active = panels.find((panel) => !panel.hidden);
  ensurePanel(active);
});

const wanted = decodeURIComponent(location.hash.slice(1));
const fromHash = tabs.find((tab) => tab.dataset.tab === wanted);
if (fromHash) select(fromHash); else ensurePanel(document.getElementById('panel-overview'));
