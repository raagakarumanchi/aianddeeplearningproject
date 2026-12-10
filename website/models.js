'use strict';

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const architectures = {
  cnn: {
    name: 'Custom CNN',
    tag: 'From scratch',
    description: 'Trained on lesion images only. A clean baseline for transfer learning.',
    roc: '0.724',
    detected: '84/116',
    fp: '2,585',
    tp: 84
  },
  resnet18: {
    name: 'ResNet18',
    tag: 'ImageNet pretrained',
    description: 'All layers fine-tuned on lesions. Asks whether transferred features beat learning from scratch.',
    roc: '0.858',
    detected: '18/116',
    fp: '100',
    tp: 18
  }
};

const lenses = {
  ranking: {
    label: 'Who ranks melanoma higher?',
    note: 'ResNet18 leads on ROC-AUC and average precision.',
    insight: 'ResNet18 ranks better (+0.135 ROC-AUC). Average precision rises from 0.036 to 0.121.'
  },
  detection: {
    label: 'Who catches more melanoma images?',
    note: 'Each dot is one of 116 held-out melanoma images.',
    insight: 'At validation-chosen thresholds, the CNN detects 84 of 116 melanomas. ResNet18 detects 18.'
  },
  alerts: {
    label: 'Who raises more false alarms?',
    note: 'False positives on non-melanoma images at the same thresholds.',
    insight: 'The CNN flags 2,585 false positives. ResNet18 flags 100 — far fewer alerts, far fewer finds.'
  }
};

const TOTAL_MELANOMA = 116;
let activeModel = 'resnet18';
let activeLens = 'ranking';
let activeFact = 0;
let factTimer = null;

const prevalenceFacts = [
  {
    value: '1 in 5',
    label: 'Americans develop skin cancer in their lifetime (AAD).'
  },
  {
    value: 'Most common',
    label: 'U.S. cancer type is skin cancer (CDC).'
  },
  {
    value: '1.57M',
    label: 'people in the U.S. were living with melanoma in 2023 (SEER).'
  },
  {
    value: 'Most deaths',
    label: 'from skin cancer are caused by melanoma (CDC).'
  },
  {
    value: '22.3',
    label: 'new melanoma cases per 100,000 people per year (SEER).'
  },
  {
    value: '2.0',
    label: 'melanoma deaths per 100,000 people per year (SEER).'
  }
];

function formatCount(value, format) {
  if (format === 'decimal3') return Number(value).toFixed(3);
  return Math.round(value).toLocaleString('en-US');
}

function animateCount(el, target, format) {
  if (reduceMotion) {
    el.textContent = formatCount(target, format);
    return;
  }
  const start = performance.now();
  const from = 0;
  const duration = 900;
  const tick = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = formatCount(from + (target - from) * eased, format);
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function buildDotGrids() {
  for (const key of Object.keys(architectures)) {
    const host = document.querySelector(`[data-dots="${key}"]`);
    if (!host || host.childElementCount) continue;
    const frag = document.createDocumentFragment();
    for (let i = 0; i < TOTAL_MELANOMA; i += 1) {
      const dot = document.createElement('i');
      if (i < architectures[key].tp) dot.classList.add('on');
      frag.appendChild(dot);
    }
    host.appendChild(frag);
  }
}

function setLens(lens) {
  activeLens = lens;
  const stage = document.querySelector('[data-stage]');
  const bars = document.querySelector('[data-bars]');
  const grid = document.querySelector('[data-grid]');
  const label = document.querySelector('[data-stage-label]');
  const note = document.querySelector('[data-stage-note]');
  const insight = document.querySelector('[data-insight]');

  for (const button of document.querySelectorAll('[data-lens]')) {
    button.setAttribute('aria-selected', String(button.dataset.lens === lens));
  }

  if (stage) stage.dataset.stage = lens;
  if (label) label.textContent = lenses[lens].label;
  if (note) note.textContent = lenses[lens].note;
  if (insight) insight.textContent = lenses[lens].insight;

  const showGrid = lens === 'detection' || lens === 'alerts';
  if (bars) bars.hidden = showGrid;
  if (grid) grid.hidden = !showGrid;

  if (lens === 'detection') {
    for (const key of Object.keys(architectures)) {
      const count = document.querySelector(`[data-grid-count="${key}"]`);
      if (count) count.textContent = `${architectures[key].tp} / ${TOTAL_MELANOMA}`;
      const dots = document.querySelector(`[data-dots="${key}"]`);
      if (!dots) continue;
      [...dots.children].forEach((dot, index) => {
        dot.classList.toggle('on', index < architectures[key].tp);
        dot.classList.toggle('warn', false);
      });
    }
  }

  if (lens === 'alerts') {
    const scale = { cnn: 80, resnet18: 8 };
    for (const key of Object.keys(architectures)) {
      const count = document.querySelector(`[data-grid-count="${key}"]`);
      if (count) count.textContent = `${architectures[key].fp} false +`;
      const dots = document.querySelector(`[data-dots="${key}"]`);
      if (!dots) continue;
      [...dots.children].forEach((dot, index) => {
        dot.classList.toggle('on', false);
        dot.classList.toggle('warn', index < scale[key]);
      });
    }
  }

  if (lens === 'ranking' && !reduceMotion) {
    requestAnimationFrame(() => {
      for (const bar of document.querySelectorAll('[data-bar]')) {
        bar.classList.remove('drawn');
        void bar.offsetWidth;
        bar.classList.add('drawn');
      }
    });
  }
}

function setModel(modelId) {
  const model = architectures[modelId];
  if (!model) return;
  activeModel = modelId;

  for (const button of document.querySelectorAll('[data-model]')) {
    button.setAttribute('aria-pressed', String(button.dataset.model === modelId));
  }
  for (const lane of document.querySelectorAll('.lane[data-focus]')) {
    lane.setAttribute('aria-pressed', String(lane.dataset.focus === modelId));
    lane.classList.toggle('is-active', lane.dataset.focus === modelId);
  }
  for (const gridLane of document.querySelectorAll('.grid-lane[data-focus]')) {
    gridLane.classList.toggle('is-active', gridLane.dataset.focus === modelId);
  }

  const name = document.getElementById('model-name');
  const tag = document.getElementById('model-tag');
  const description = document.getElementById('model-description');
  const roc = document.getElementById('model-roc');
  const detected = document.getElementById('model-detected');
  const fp = document.getElementById('model-fp');
  const detail = document.getElementById('model-detail');

  if (name) name.textContent = model.name;
  if (tag) tag.textContent = model.tag;
  if (description) description.textContent = model.description;
  if (roc) roc.textContent = model.roc;
  if (detected) detected.textContent = model.detected;
  if (fp) fp.textContent = model.fp;
  if (detail) {
    detail.classList.remove('flash');
    void detail.offsetWidth;
    detail.classList.add('flash');
  }
}

function observeCounts() {
  const nodes = document.querySelectorAll('[data-count]');
  if (!nodes.length) return;
  const run = () => {
    for (const node of nodes) {
      animateCount(node, Number(node.dataset.count), node.dataset.format);
    }
  };
  if (reduceMotion) {
    run();
    return;
  }
  const observer = new IntersectionObserver((entries, obs) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      run();
      obs.disconnect();
    }
  }, { threshold: 0.35 });
  const results = document.getElementById('results');
  if (results) observer.observe(results);
}

function setupParallax() {
  const hero = document.querySelector('[data-parallax]');
  const core = document.querySelector('[data-core]');
  if (!hero || !core || reduceMotion) return;

  hero.addEventListener('pointermove', (event) => {
    const rect = hero.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width - 0.5) * 18;
    const y = ((event.clientY - rect.top) / rect.height - 0.5) * 18;
    core.style.transform = `translate(${x}px, ${y}px) scale(1.04)`;
  });
  hero.addEventListener('pointerleave', () => {
    core.style.transform = '';
  });
}

function setFact(index, { user = false } = {}) {
  const fact = prevalenceFacts[index];
  if (!fact) return;
  activeFact = index;

  const value = document.querySelector('[data-fact-value]');
  const label = document.querySelector('[data-fact-label]');
  const stage = document.querySelector('.fact-stage');
  const scene = document.querySelector('[data-why]');

  for (const dial of document.querySelectorAll('[data-fact]')) {
    dial.setAttribute('aria-selected', String(Number(dial.dataset.fact) === index));
  }

  if (value) value.textContent = fact.value;
  if (label) label.textContent = fact.label;

  if (stage) {
    stage.classList.remove('is-swap');
    void stage.offsetWidth;
    stage.classList.add('is-swap');
  }
  if (scene) {
    scene.classList.add('is-shifting');
    window.setTimeout(() => scene.classList.remove('is-shifting'), reduceMotion ? 0 : 700);
  }

  if (user) restartFactCycle();
}

function restartFactCycle() {
  if (factTimer) window.clearInterval(factTimer);
  if (reduceMotion || !document.querySelector('[data-why]')) return;
  factTimer = window.setInterval(() => {
    setFact((activeFact + 1) % prevalenceFacts.length);
  }, 4200);
}

let demoModel = 'resnet18';
let demoFile = null;
let demoRevision = 0;

function clearDemoResult() {
  demoRevision += 1;
  const metrics = document.getElementById('demo-metrics');
  const status = document.getElementById('demo-status');
  const gradcamWrap = document.getElementById('demo-gradcam-wrap');
  const gradcamImg = document.getElementById('demo-gradcam');
  const compareWrap = document.getElementById('demo-compare-wrap');
  if (metrics) metrics.hidden = true;
  if (gradcamWrap) gradcamWrap.hidden = true;
  if (gradcamImg) gradcamImg.removeAttribute('src');
  if (compareWrap) compareWrap.hidden = true;
  if (status) status.textContent = demoFile ? 'Click Score image or Compare both.' : 'Choose an image to score.';
}

function selectDemoFile(file) {
  demoFile = file;
  clearDemoResult();
  if (file) showDemoPreview(file);
  else {
    const preview = document.getElementById('demo-preview');
    if (preview) preview.hidden = true;
  }
}

function setDemoModel(name) {
  if (!architectures[name]) return;
  if (demoModel !== name) {
    demoModel = name;
    clearDemoResult();
  }
  for (const button of document.querySelectorAll('[data-demo-model]')) {
    button.setAttribute('aria-pressed', String(button.dataset.demoModel === name));
  }
}

function showDemoPreview(file) {
  const preview = document.getElementById('demo-preview');
  if (!preview || !file) return;
  const url = URL.createObjectURL(file);
  preview.hidden = false;
  preview.onload = () => URL.revokeObjectURL(url);
  preview.src = url;
}

function renderDemoResult(payload) {
  const status = document.getElementById('demo-status');
  const metrics = document.getElementById('demo-metrics');
  const compareWrap = document.getElementById('demo-compare-wrap');
  const disclaimer = document.getElementById('demo-disclaimer');
  if (compareWrap) compareWrap.hidden = true;
  if (disclaimer && payload.disclaimer) disclaimer.textContent = payload.disclaimer;

  if (payload.status === 'weights_missing') {
    if (status) status.textContent = payload.message;
    if (metrics) metrics.hidden = true;
    return;
  }

  if (status) {
    status.textContent = payload.decision || 'Demo score ready.';
  }
  if (metrics) metrics.hidden = false;
  const modelName = document.getElementById('demo-model-name');
  const mode = document.getElementById('demo-mode');
  const probability = document.getElementById('demo-probability');
  const threshold = document.getElementById('demo-threshold');
  const decision = document.getElementById('demo-decision');
  const gradcamWrap = document.getElementById('demo-gradcam-wrap');
  const gradcamImg = document.getElementById('demo-gradcam');
  if (modelName) modelName.textContent = architectures[payload.model]?.name || payload.model;
  if (mode) {
    if (payload.tta && payload.single_pass_probability != null) {
      mode.textContent = `${payload.tta_views || 4}-view TTA (single: ${Number(payload.single_pass_probability).toFixed(3)})`;
    } else {
      mode.textContent = 'Single pass';
    }
  }
  if (probability) probability.textContent = Number(payload.probability).toFixed(3);
  if (threshold) threshold.textContent = Number(payload.threshold).toFixed(3);
  if (decision) {
    decision.textContent = payload.above_threshold ? 'Above threshold' : 'Below threshold';
  }
  if (gradcamWrap && gradcamImg) {
    if (payload.gradcam_data_url) {
      gradcamImg.src = payload.gradcam_data_url;
      gradcamWrap.hidden = false;
    } else {
      gradcamImg.removeAttribute('src');
      gradcamWrap.hidden = true;
    }
  }
}

async function predictSingle(modelName, useTta) {
  const body = new FormData();
  body.append('model', modelName);
  body.append('tta', useTta ? 'true' : 'false');
  body.append('image', demoFile, demoFile.name || 'upload.jpg');
  const response = await fetch('/api/predict', { method: 'POST', body });
  const payload = await response.json();
  if (!response.ok && !payload.status) {
    throw new Error(payload.detail || 'Demo request failed');
  }
  return payload;
}

async function runDemo(event) {
  event.preventDefault();
  const status = document.getElementById('demo-status');
  const metrics = document.getElementById('demo-metrics');
  const compareWrap = document.getElementById('demo-compare-wrap');
  const run = document.getElementById('demo-run');
  const compareBtn = document.getElementById('demo-compare');
  if (!demoFile) {
    if (status) status.textContent = 'Upload an image first, or choose a sample lesion.';
    return;
  }
  if (metrics) metrics.hidden = true;
  if (compareWrap) compareWrap.hidden = true;
  if (status) status.textContent = 'Scoring with the course demo model…';
  if (run) run.disabled = true;
  if (compareBtn) compareBtn.disabled = true;

  const revision = demoRevision;
  const ttaToggle = document.getElementById('demo-tta');
  const useTta = !(ttaToggle && !ttaToggle.checked);

  try {
    const payload = await predictSingle(demoModel, useTta);
    if (revision !== demoRevision) return;
    renderDemoResult(payload);
  } catch (error) {
    if (status && revision === demoRevision) {
      status.textContent = error.message || 'Demo request failed. Is the inference service running?';
    }
  } finally {
    if (run) run.disabled = false;
    if (compareBtn) compareBtn.disabled = false;
  }
}

async function runCompareDemo() {
  const status = document.getElementById('demo-status');
  const metrics = document.getElementById('demo-metrics');
  const gradcamWrap = document.getElementById('demo-gradcam-wrap');
  const compareWrap = document.getElementById('demo-compare-wrap');
  const run = document.getElementById('demo-run');
  const compareBtn = document.getElementById('demo-compare');
  if (!demoFile) {
    if (status) status.textContent = 'Upload an image first, or choose a sample lesion.';
    return;
  }
  if (metrics) metrics.hidden = true;
  if (gradcamWrap) gradcamWrap.hidden = true;
  if (compareWrap) compareWrap.hidden = true;
  if (status) status.textContent = 'Comparing Custom CNN and ResNet18…';
  if (run) run.disabled = true;
  if (compareBtn) compareBtn.disabled = true;

  const revision = demoRevision;
  const ttaToggle = document.getElementById('demo-tta');
  const useTta = !(ttaToggle && !ttaToggle.checked);

  try {
    const [cnnRes, resnetRes] = await Promise.all([
      predictSingle('cnn', useTta),
      predictSingle('resnet18', useTta),
    ]);
    if (revision !== demoRevision) return;
    const modeLabel = useTta ? '4-view TTA' : 'Single pass';
    if (status) status.textContent = `Side-by-side comparison ready (${modeLabel}).`;
    for (const [key, payload] of [['cnn', cnnRes], ['resnet18', resnetRes]]) {
      const probEl = document.getElementById(`demo-compare-${key}-prob`);
      const threshEl = document.getElementById(`demo-compare-${key}-thresh`);
      const decEl = document.getElementById(`demo-compare-${key}-decision`);
      const camEl = document.getElementById(`demo-compare-${key}-cam`);
      if (probEl) probEl.textContent = Number(payload.probability).toFixed(3);
      if (threshEl) threshEl.textContent = Number(payload.threshold).toFixed(3);
      if (decEl) decEl.textContent = payload.above_threshold ? 'Above threshold' : 'Below threshold';
      if (camEl) {
        if (payload.gradcam_data_url) {
          camEl.src = payload.gradcam_data_url;
          camEl.hidden = false;
        } else {
          camEl.hidden = true;
        }
      }
    }
    if (compareWrap) compareWrap.hidden = false;
  } catch (error) {
    if (status && revision === demoRevision) {
      status.textContent = error.message || 'Comparison request failed.';
    }
  } finally {
    if (run) run.disabled = false;
    if (compareBtn) compareBtn.disabled = false;
  }
}

function setupDemo() {
  const form = document.getElementById('demo-form');
  const input = document.getElementById('demo-file');
  const drop = document.querySelector('[data-drop]');
  const compareBtn = document.getElementById('demo-compare');
  if (!form || !input) return;

  setDemoModel(demoModel);
  form.addEventListener('submit', runDemo);
  if (compareBtn) compareBtn.addEventListener('click', runCompareDemo);
  input.addEventListener('change', () => {
    selectDemoFile(input.files?.[0] || null);
  });

  if (drop) {
    for (const type of ['dragenter', 'dragover']) {
      drop.addEventListener(type, (event) => {
        event.preventDefault();
        drop.classList.add('is-hot');
      });
    }
    for (const type of ['dragleave', 'drop']) {
      drop.addEventListener(type, (event) => {
        event.preventDefault();
        drop.classList.remove('is-hot');
      });
    }
    drop.addEventListener('drop', (event) => {
      const file = event.dataTransfer && event.dataTransfer.files[0];
      if (!file) return;
      selectDemoFile(file);
    });
  }

  for (const button of document.querySelectorAll('[data-sample]')) {
    button.addEventListener('click', async () => {
      const status = document.getElementById('demo-status');
      const revision = ++demoRevision;
      try {
        const response = await fetch(button.dataset.sample);
        if (!response.ok) throw new Error('Sample photo unavailable');
        const blob = await response.blob();
        if (revision !== demoRevision) return;
        const filename = button.dataset.sampleName || 'sample.jpg';
        selectDemoFile(new File([blob], filename, { type: blob.type || 'image/jpeg' }));
        if (status) status.textContent = `${button.textContent} loaded. Click Score image or Compare both.`;
      } catch (error) {
        if (status && revision === demoRevision) status.textContent = 'Could not load the sample photo.';
      }
    });
  }
}

function setupInteractions() {
  document.addEventListener('click', (event) => {
    const demo = event.target.closest('[data-demo-model]');
    if (demo) {
      setDemoModel(demo.dataset.demoModel);
      return;
    }
    const fact = event.target.closest('[data-fact]');
    if (fact) {
      setFact(Number(fact.dataset.fact), { user: true });
      return;
    }
    const lens = event.target.closest('[data-lens]');
    if (lens) {
      setLens(lens.dataset.lens);
      return;
    }
    const model = event.target.closest('[data-model]');
    if (model) {
      setModel(model.dataset.model);
      return;
    }
    const focus = event.target.closest('[data-focus]');
    if (focus) setModel(focus.dataset.focus);
  });
}

buildDotGrids();
setupInteractions();
setupDemo();
setupParallax();
observeCounts();
setModel(activeModel);
setLens(activeLens);
setFact(0);
restartFactCycle();

for (const bar of document.querySelectorAll('[data-bar]')) {
  bar.classList.add('drawn');
}
