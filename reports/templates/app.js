// Tabs (roving focus) and one shared tooltip. No framework, no build step.

const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

function select(tab, { focus = false } = {}) {
  for (const other of tabs) {
    const active = other === tab;
    other.setAttribute('aria-selected', String(active));
    other.tabIndex = active ? 0 : -1;
  }
  for (const panel of panels) {
    panel.hidden = panel.id !== tab.getAttribute('aria-controls');
  }
  if (focus) tab.focus();
  if (history.replaceState) history.replaceState(null, '', '#' + tab.dataset.tab);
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

const wanted = decodeURIComponent(location.hash.slice(1));
const fromHash = tabs.find((tab) => tab.dataset.tab === wanted);
if (fromHash) select(fromHash);

// Tooltip: data-tip on any element with a hit area.
const tip = document.getElementById('tip');
function show(event) {
  const target = event.target.closest('[data-tip]');
  if (!target) return hide();
  tip.textContent = target.dataset.tip;
  tip.classList.add('on');
  move(event);
}
function move(event) {
  if (!tip.classList.contains('on')) return;
  const pad = 14;
  const width = tip.offsetWidth;
  const x = Math.min(window.innerWidth - width - pad, event.clientX + pad);
  tip.style.left = Math.max(pad, x) + 'px';
  tip.style.top = Math.min(window.innerHeight - tip.offsetHeight - pad, event.clientY + pad) + 'px';
}
function hide() { tip.classList.remove('on'); }

document.addEventListener('pointermove', (event) => {
  if (!tip.classList.contains('on')) return;
  move(event);
});
document.addEventListener('pointerover', show);
document.addEventListener('pointerout', (event) => {
  if (event.target.closest('[data-tip]') && !event.relatedTarget?.closest?.('[data-tip]')) hide();
});
document.addEventListener('focusin', (event) => {
  const target = event.target.closest('[data-tip]');
  if (!target) return;
  const rect = target.getBoundingClientRect();
  show({ target, clientX: rect.right, clientY: rect.top });
});
document.addEventListener('focusout', hide);
document.addEventListener('scroll', hide, { passive: true });

// Metric switch inside an encoder tab: acc@1 vs acc@5.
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
    });
  }
}
