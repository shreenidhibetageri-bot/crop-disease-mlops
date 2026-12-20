/*
  The one place pages get facts about the model from. Load it after i18n.js.
  Figures come from GET /stats, for the model the server runs. When the API cannot be reached,
  accuracy, model and class cards show the new model (v1); speed and the chatbot's and About
  page's technical text show the old one, marked v0.
  The wording is in i18n.js (acc_claim, acc_claim_v0, lat_claim). A lab figure never appears
  without the real-world one.

  data-acc="top1 | claim | model | classes | model_tag | latency | latency_note" fills an
  element that holds nothing but text. A card whose speed is not known is hidden.
*/
(function () {
  'use strict';

  const API = 'http://localhost:8000';
  const FIGURES = {
    v1: { version: 'v1', model: 'ConvNeXt-Tiny', classes: 71, crops: 32, lab: '99.1%', top1: '60.6%', top3: '93.2%', n: 236, c: 27,
      latency: null, framework: 'PyTorch', pretrained: 'ImageNet-22k (about 14M images)' },
    v0: { version: 'v0', model: 'EfficientNetB0', classes: 38, crops: 14, lab: '97.76%', top1: '9.7%', n: 236, c: 27,
      latency: '0.098 s', framework: 'TensorFlow', pretrained: '1.2M ImageNet images' }
  };
  let current = FIGURES.v1; // for accuracy, model and class cards
  let running = FIGURES.v0; // for speed and technical text; the same as current once /stats has answered

  function claim(figures) {
    const f = figures || current;
    return CropI18n.t(f.version === 'v0' ? 'acc_claim_v0' : 'acc_claim').replace(/\{(\w+)\}/g, (_, key) => f[key]);
  }

  const modelTag = () => `${running.model} (${running.version})`;

  function latencyNote() {
    if (!running.latency) return '';
    return running.version === 'v0'
      ? CropI18n.t('v1_model_old') + ': ' + CropI18n.t('stat_scan')
      : CropI18n.t('lat_claim').replace('{latency}', running.latency);
  }

  // Chatbot answers: {claim} is the accuracy shown on the pages, the rest is the running model.
  // The "built using" part of the accuracy answer describes v0, so v1 leaves it out.
  function fill(text) {
    if (text.includes('{claim}') && current.version === 'v1') text = text.split('<br><br>📊')[0];
    const about = running.version === 'v1' ? 'about ' : '';
    const values = {
      ...running, claim: claim(), model_claim: claim(running), model: modelTag(),
      latency: running.latency ? ` (${about}${running.latency})` : ''
    };
    return text.replace(/\{(\w+)\}/g, (whole, key) => key in values ? values[key] : whole);
  }

  function render() {
    document.querySelectorAll('[data-acc]').forEach(el => {
      const key = el.dataset.acc;
      el.textContent = key === 'claim' ? claim() : key === 'model_tag' ? modelTag()
        : key === 'latency_note' ? latencyNote() : key === 'latency' ? running.latency : current[key];
      if (key === 'latency') el.closest('.card, .brand-stat').style.display = running.latency ? '' : 'none';
    });
  }

  async function getStats(query) {
    const response = await fetch(API + '/stats' + query, { signal: AbortSignal.timeout(3000) });
    if (!response.ok) throw new Error('/stats ' + response.status);
    return response.json();
  }

  // '0.27s' -> '0.27 s'
  const seconds = text => text ? text.replace(/(\d)s$/, '$1 s') : null;

  async function load() {
    const stats = await getStats('');
    const isV1 = stats.model_version === 'v1';
    if (!isV1) {
      current = { ...FIGURES.v0, model: stats.model, classes: stats.total_classes, lab: stats.accuracy, latency: seconds(stats.response_time) };
      running = current;
      render();
    }
    // The v0 reply has only a lab figure; its photo score is in the v1 reply.
    const { lab_val: lab, plantdoc: photos } = (isV1 ? stats : await getStats('?model=v1')).evaluations;
    const shared = { n: photos.images, c: photos.classes };
    current = isV1
      ? { ...FIGURES.v1, model: stats.model, classes: stats.total_classes, crops: stats.total_crops, latency: seconds(stats.response_time),
          lab: lab.top1, top1: photos.top1, top3: photos.top3, ...shared }
      : { ...current, top1: photos.v0_top1, ...shared };
    running = current;
    render();
  }

  window.CropAccuracy = { claim, fill, get current() { return current; }, get running() { return running; } };
  CropI18n.onChange(render);
  render();
  load().catch(() => {}); // API off: the fallback figures stay
})();
