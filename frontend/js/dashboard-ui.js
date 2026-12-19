/*
  Presentation helpers for dashboard.html. Needs icons.js, motion.js and i18n.js,
  and loads before the page's own script. Nothing here calls the API.

  UI.busy(...regions)         start skeletons, returns a function that hands them off
  UI.done(handler, ok)        check mark or shake on the visible button calling handler()
  UI.chart(id, factory)       draw a Chart.js chart; factory(true) is the expanded version
  UI.dialog(html, options)    staged dialog, returns { node, close }
  UI.details[prefix](n, box)  fills an expanded card whose key is "prefix-n"
*/
(function () {
  'use strict';

  const $ = id => document.getElementById(id);
  const t = key => CropI18n.t(key);
  const icon = (name, size) => CropIcons.svg(name, { size });
  const esc = value => String(value === undefined || value === null ? '' : value)
    .replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  // Messages and stored notifications start with an emoji; the design has none.
  const plain = text => String(text).replace(/^(?:\p{Extended_Pictographic}|\p{Emoji_Modifier}|\uFE0F|\u200D|\s)+/u, '');

  const EMOJI = {
    '🌧️': 'cloud-rain', '🚨': 'alert-triangle', '⚠️': 'alert-triangle', '🆘': 'alert-triangle', '📅': 'calendar',
    '💰': 'banknote', '📋': 'clock', '💧': 'droplet', '🌿': 'leaf', '🌾': 'sprout', '🌱': 'sprout', '🛡️': 'shield',
    '💡': 'sparkle', '🚁': 'drone', '🔮': 'activity', '📈': 'bar-chart', '🎙️': 'mic', '🤖': 'sparkle', '🚜': 'banknote', '🎉': 'sparkle'
  };
  const emojiIcon = (emoji, size) => icon(EMOJI[emoji] || 'leaf', size);

  function weatherIcon(code, size) {
    const name = code <= 1 ? 'sun' : code === 2 ? 'cloud-sun' : code === 3 ? 'cloud' : code <= 48 ? 'cloud-fog'
      : code >= 95 ? 'cloud-lightning' : code >= 71 && code <= 77 ? 'cloud-snow' : 'cloud-rain';
    return icon(code === undefined ? 'cloud' : name, size);
  }

  /* ---------- Small templates ---------- */
  const badge = (kind, label) => `<span class="badge badge--${kind}">${esc(label)}</span>`;
  const demoBadge = key => `<span class="badge badge--high badge--demo">${esc(t(key || 'd_demo'))}</span>`;
  const meter = (confidence, inline) => `<span class="meter${inline ? ' meter--inline' : ''}"><span class="meter__value">${esc(confidence)}</span>` +
    `<span class="meter__track"><span class="meter__fill" style="--value:${parseFloat(confidence) || 0}%"></span></span></span>`;
  const facts = rows => `<dl class="facts">${rows.filter(r => r[1] !== undefined && r[1] !== null && r[1] !== '')
    .map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>`;
  const empty = (name, text, action) => `<div class="empty-state"><span class="empty-state__icon">${icon(name, 22)}</span><div>${esc(text)}</div>${action || ''}</div>`;
  const scanLink = () => `<button type="button" class="link" onclick="goToScan()">${esc(t('d_scan_leaf'))}</button>`;

  // Severity is shown only when the scan has one. Otherwise: healthy or diseased.
  function severity(item) {
    if (item.healthStatus === 'Healthy') return { kind: 'healthy', label: t('st_healthy') };
    const value = String((item.recommendation && item.recommendation.severity) || '').toLowerCase();
    const known = { critical: ['critical', 'd_critical'], high: ['high', 'd_high'], medium: ['moderate', 'd_moderate'], moderate: ['moderate', 'd_moderate'], low: ['moderate', 'd_low'] }[value];
    return known ? { kind: known[0], label: t(known[1]) } : { kind: 'critical', label: t('st_diseased') };
  }
  const thumb = (item, kind) => item.image
    ? `<span class="leaf-thumb leaf-thumb--${kind}"><img src="${esc(item.image)}" alt=""></span>`
    : `<span class="leaf-thumb leaf-thumb--${kind}">${icon('leaf', 20)}</span>`;

  const locale = () => CropI18n.lang() + '-IN';
  function when(value) {
    const date = new Date(value);
    if (isNaN(date)) return '';
    const time = date.toLocaleTimeString(locale(), { hour: '2-digit', minute: '2-digit', hour12: false });
    const start = new Date(); start.setHours(0, 0, 0, 0);
    if (date >= start) return `${t('d_today')}, ${time}`;
    if (date >= start - 864e5) return `${t('d_yesterday')}, ${time}`;
    return `${date.toLocaleDateString(locale(), { day: 'numeric', month: 'short' })}, ${time}`;
  }

  /* ---------- Demo data labels ---------- */
  // Marks a card whose numbers are made up or simulated: a badge in its heading,
  // and the same badge in its expanded copy. badge = false only marks it.
  function demo(node, on, badge) {
    node = typeof node === 'string' ? $(node) : node;
    if (!node) return;
    node.toggleAttribute('data-demo', !!on);
    let flag = node.querySelector(':scope > .demo-flag, :scope > .card-head > .demo-flag');
    if (!on || badge === false) { if (flag) flag.remove(); return; }
    if (!flag) {
      flag = document.createElement('span');
      flag.className = 'badge badge--high badge--demo demo-flag';
      flag.dataset.i18n = 'd_demo';
      (node.querySelector(':scope > .card-head') || node).appendChild(flag);
    }
    flag.textContent = t('d_demo');
  }

  /* ---------- Loading and button states ---------- */
  function busy(...regions) {
    const list = regions.map(r => (typeof r === 'string' ? $(r) : r)).filter(Boolean);
    list.forEach(Motion.skeleton.start);
    return () => { list.forEach(Motion.skeleton.handoff); };
  }

  const buttonFor = handler => [...document.querySelectorAll(`button[onclick="${handler}()"]`)].find(n => n.getClientRects().length);
  function work(handler, promise) { Motion.progressButton(buttonFor(handler), promise).catch(() => {}); }
  // Instant saves go straight to the check mark instead of showing a fake bar.
  const done = (handler, ok) => work(handler, ok === false ? Promise.reject(new Error('invalid')) : Promise.resolve());

  const menu = name => document.querySelector(`.menu-item[onclick*="'${name}'"]`);

  /* ---------- Section switch: 160ms cross-fade, the new one rises 6px ---------- */
  function swap(previous, next) {
    document.body.dataset.section = next.id;
    document.querySelectorAll('.section--leaving').forEach(n => n.classList.remove('section--leaving'));
    if (previous === next) return;
    scrollTo({ top: 0, behavior: 'instant' });
    if (Motion.reduced()) return;
    const timing = { duration: 160, easing: 'cubic-bezier(.2,.8,.2,1)' };
    if (previous) {
      previous.classList.add('section--leaving');
      const clear = () => previous.classList.remove('section--leaving');
      previous.animate({ opacity: [1, 0] }, timing).finished.then(clear, clear);
    }
    next.animate({ opacity: [0, 1], translate: ['0 6px', '0 0'] }, timing);
  }

  /* ---------- Dialogs: always Stage the Focus ---------- */
  function dialog(html, options) {
    const { label, dismiss = true, onClose } = options || {};
    const before = document.activeElement;
    const node = document.createElement('div');
    node.className = 'dialog card';
    node.setAttribute('role', 'dialog');
    node.setAttribute('aria-modal', 'true');
    if (label) node.setAttribute('aria-label', label);
    node.innerHTML = html;
    document.body.appendChild(node);
    const staged = Motion.stage(node, {
      raised: true, lift: false, dismiss,
      onClose() {
        node.inert = true;
        const out = node.animate({ opacity: [1, 0] }, { duration: Motion.reduced() ? 1 : 160, fill: 'forwards' });
        out.finished.then(() => node.remove(), () => node.remove());
        if (before && before.isConnected) before.focus({ preventScroll: true });
        if (onClose) onClose();
      }
    });
    node.animate(Motion.reduced() ? { opacity: [0, 1] } : { opacity: [0, 1], translate: ['0 8px', '0 0'] }, { duration: 160, easing: 'cubic-bezier(.2,.8,.2,1)' });
    return { node, close: staged.close };
  }

  /* ---------- Charts ---------- */
  const css = name => getComputedStyle(document.body).getPropertyValue(name).trim();
  const factories = {};
  const charts = {};
  let bigChart = null;

  function chartDefaults() {
    if (typeof Chart === 'undefined') return;
    Chart.defaults.font.family = css('--font-ui');
    Chart.defaults.font.size = 12;
    Chart.defaults.color = css('--text-muted');
    Chart.defaults.borderColor = css('--line');
    Chart.defaults.animation.duration = Motion.reduced() ? 0 : 320;
    Object.assign(Chart.defaults.plugins.legend.labels, { usePointStyle: true, pointStyle: 'circle', boxWidth: 8, boxHeight: 8 });
    Object.assign(Chart.defaults.plugins.tooltip, { backgroundColor: css('--ink'), cornerRadius: 10, padding: 10, displayColors: false });
  }
  function chart(id, factory) {
    chartDefaults();
    factories[id] = factory;
    delete $(id).parentElement.dataset.empty;
    if (charts[id]) charts[id].destroy();
    charts[id] = new Chart($(id), factory());
    return charts[id];
  }
  // Nothing to plot: say so in the chart's place.
  function noChart(id, text) {
    if (charts[id]) charts[id].destroy();
    delete charts[id];
    delete factories[id];
    $(id).parentElement.dataset.empty = text;
  }
  // After a theme change the colours are read again.
  function redrawCharts() { if (typeof Chart !== 'undefined') Object.keys(charts).forEach(id => chart(id, factories[id])); }

  /* ---------- Expand in place: what each card has more of ---------- */
  const details = {
    chart(id, box) {
      if (!factories[id]) return;
      box.innerHTML = '<div class="chart-large"><canvas></canvas></div>';
      bigChart = new Chart(box.querySelector('canvas'), factories[id](true));
    }
  };
  document.addEventListener('expand:open', e => {
    const { key, detail } = e.detail;
    const cut = key.indexOf('-');
    const fill = details[key.slice(0, cut)];
    detail.classList.remove('on-ink'); // the panel is reused; ink cards add it back
    if (fill) fill(key.slice(cut + 1), detail);
    const card = e.detail.card;
    // A card with its own badge already shows it in the copied summary.
    if (card.closest('[data-demo]') && !card.querySelector('.badge--demo')) detail.insertAdjacentHTML('afterbegin', `<p>${demoBadge()}</p>`);
  });
  document.addEventListener('expand:close', () => { if (bigChart) { bigChart.destroy(); bigChart = null; } });

  /* ---------- Language ---------- */
  function applyHints() {
    document.querySelectorAll('[data-i18n-hold]').forEach(n => {
      n.dataset.holdHint = t(n.dataset.i18nHold);
      n.setAttribute('aria-description', n.dataset.holdHint);
    });
    document.querySelectorAll('[data-i18n-aria]').forEach(n => { n.setAttribute('aria-label', t(n.dataset.i18nAria)); n.title = t(n.dataset.i18nAria); });
    document.querySelectorAll('select[data-lang-select], #setLanguage').forEach(n => { n.value = CropI18n.lang(); });
  }

  window.UI = {
    $, t, icon, esc, plain, emojiIcon, weatherIcon, badge, demoBadge, demo, meter, facts, empty, scanLink, severity, thumb, locale, when,
    busy, work, done, menu, swap, dialog, css, chart, noChart, redrawCharts, details, applyHints,
    held: () => Motion.hold.isConfirmed()
  };
})();
