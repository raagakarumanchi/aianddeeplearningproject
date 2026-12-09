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
  if (metrics) metrics.hidden = true;
  if (status) status.textContent = demoFile ? 'Click Score image to run the demo.' : 'Choose an image to score.';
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
  const disclaimer = document.getElementById('demo-disclaimer');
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
  const probability = document.getElementById('demo-probability');
  const threshold = document.getElementById('demo-threshold');
  const decision = document.getElementById('demo-decision');
  if (modelName) modelName.textContent = architectures[payload.model]?.name || payload.model;
  if (probability) {
    const rawText = Number(payload.probability).toFixed(3);
    probability.textContent =
      payload.calibrated_probability != null
        ? `${rawText} (Platt: ${(Number(payload.calibrated_probability) * 100).toFixed(1)}%)`
        : rawText;
  }
  if (threshold) threshold.textContent = Number(payload.threshold).toFixed(3);
  if (decision) {
    decision.textContent = payload.above_threshold ? 'Above threshold' : 'Below threshold';
  }
}

async function runDemo(event) {
  event.preventDefault();
  const status = document.getElementById('demo-status');
  const metrics = document.getElementById('demo-metrics');
  const run = document.getElementById('demo-run');
  if (!demoFile) {
    if (status) status.textContent = 'Upload an image first, or use the NCI sample photo.';
    return;
  }
  if (metrics) metrics.hidden = true;
  if (status) status.textContent = 'Scoring with the course demo model…';
  if (run) run.disabled = true;

  const revision = demoRevision;
  const body = new FormData();
  body.append('model', demoModel);
  body.append('image', demoFile, demoFile.name || 'upload.jpg');

  try {
    const response = await fetch('/api/predict', { method: 'POST', body });
    const payload = await response.json();
    if (revision !== demoRevision) return;
    if (!response.ok && !payload.status) {
      throw new Error(payload.detail || 'Demo request failed');
    }
    renderDemoResult(payload);
  } catch (error) {
    if (status && revision === demoRevision) {
      status.textContent = error.message || 'Demo request failed. Is the inference service running?';
    }
  } finally {
    if (run) run.disabled = false;
  }
}

function setupDemo() {
  const form = document.getElementById('demo-form');
  const input = document.getElementById('demo-file');
  const drop = document.querySelector('[data-drop]');
  if (!form || !input) return;

  setDemoModel(demoModel);
  form.addEventListener('submit', runDemo);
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
        selectDemoFile(new File([blob], 'melanoma-nci.jpg', { type: blob.type || 'image/jpeg' }));
        if (status) status.textContent = 'NCI sample loaded. Click Score image to run the demo.';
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

const deferralData = {
  epistemic_std: [
    { cov: 100, fp: 1560, defFp: 0, fn: 19, auc: 0.8739 },
    { cov: 95, fp: 1537, defFp: 23, fn: 17, auc: 0.8770 },
    { cov: 90, fp: 1506, defFp: 54, fn: 16, auc: 0.8794 },
    { cov: 85, fp: 1441, defFp: 119, fn: 15, auc: 0.8806 },
    { cov: 80, fp: 1352, defFp: 208, fn: 14, auc: 0.8841 },
    { cov: 70, fp: 1108, defFp: 452, fn: 11, auc: 0.8976 }
  ],
  predictive_entropy: [
    { cov: 100, fp: 1560, defFp: 0, fn: 19, auc: 0.8739 },
    { cov: 95, fp: 1560, defFp: 0, fn: 17, auc: 0.8748 },
    { cov: 90, fp: 1560, defFp: 0, fn: 14, auc: 0.8770 },
    { cov: 85, fp: 1560, defFp: 0, fn: 9, auc: 0.8825 },
    { cov: 80, fp: 1485, defFp: 75, fn: 6, auc: 0.8897 },
    { cov: 70, fp: 1092, defFp: 468, fn: 6, auc: 0.8997 }
  ]
};

function setupDeferralExplorer() {
  const host = document.querySelector('[data-deferral]');
  const slider = document.getElementById('deferral-coverage');
  if (!host || !slider) return;

  let activeSignal = 'epistemic_std';

  const render = () => {
    const idx = Math.min(Math.max(Number(slider.value) || 0, 0), 5);
    const row = deferralData[activeSignal][idx];
    const covLabel = document.getElementById('deferral-coverage-label');
    const defLabel = document.getElementById('deferral-deferred-label');
    const fpEl = document.getElementById('def-retained-fp');
    const defFpEl = document.getElementById('def-deferred-fp');
    const fnEl = document.getElementById('def-retained-fn');
    const aucEl = document.getElementById('def-retained-auc');
    if (covLabel) covLabel.textContent = `${row.cov}%`;
    if (defLabel) {
      defLabel.textContent = row.cov === 100
        ? '(all cases automated)'
        : `(${100 - row.cov}% deferred to specialist review)`;
    }
    if (fpEl) fpEl.textContent = row.fp.toLocaleString('en-US');
    if (defFpEl) defFpEl.textContent = row.defFp.toLocaleString('en-US');
    if (fnEl) fnEl.textContent = String(row.fn);
    if (aucEl) aucEl.textContent = row.auc.toFixed(3);
  };

  slider.addEventListener('input', render);
  host.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-deferral-signal]');
    if (!btn) return;
    activeSignal = btn.dataset.deferralSignal;
    for (const b of host.querySelectorAll('[data-deferral-signal]')) {
      b.setAttribute('aria-pressed', String(b === btn));
    }
    render();
  });
  render();
}

function setupProtoShell() {
  // 1. Dark / Light theme toggle (defaults to Proto dark mode)
  const applyTheme = (mode) => {
    document.documentElement.classList.toggle('light', mode === 'light');
    for (const btn of document.querySelectorAll('[data-theme-set]')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.themeSet === mode));
    }
    try {
      localStorage.setItem('lesion-lab-theme', mode);
    } catch (_) {}
  };

  let savedTheme = 'dark';
  try {
    const stored = localStorage.getItem('lesion-lab-theme');
    if (stored === 'light' || stored === 'dark') savedTheme = stored;
  } catch (_) {}
  applyTheme(savedTheme);

  for (const btn of document.querySelectorAll('[data-theme-set]')) {
    btn.addEventListener('click', () => applyTheme(btn.dataset.themeSet));
  }

  // 2. Sidebar live filter + Cmd/Ctrl+K shortcut
  const filterInput = document.getElementById('sidebar-filter');
  const sidebarLinks = Array.from(document.querySelectorAll('.sidebar-link'));
  if (filterInput) {
    filterInput.addEventListener('input', () => {
      const q = filterInput.value.trim().toLowerCase();
      for (const link of sidebarLinks) {
        const match = !q || link.textContent.toLowerCase().includes(q);
        link.classList.toggle('is-hidden', !match);
      }
    });
    document.addEventListener('keydown', (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        filterInput.focus();
        filterInput.select();
      }
    });
  }

  // 3. Scroll-spy for left sidebar and right "On this page" TOC
  const spyTargets = Array.from(document.querySelectorAll('[data-toc-link]'))
    .map((el) => document.getElementById(el.dataset.tocLink))
    .filter(Boolean);
  if (spyTargets.length && 'IntersectionObserver' in window) {
    const setActive = (id) => {
      for (const a of document.querySelectorAll('[data-toc-link]')) {
        a.classList.toggle('is-active', a.dataset.tocLink === id);
      }
      for (const a of document.querySelectorAll('[data-spy-link]')) {
        a.classList.toggle('is-active', a.dataset.spyLink === id);
      }
    };
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting);
        if (visible.length) {
          visible.sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
          setActive(visible[0].target.id);
        }
      },
      { rootMargin: '-80px 0px -65% 0px', threshold: 0 }
    );
    for (const section of spyTargets) observer.observe(section);
  }
}

buildDotGrids();
setupInteractions();
setupDemo();
setupDeferralExplorer();
setupProtoShell();
setupParallax();
observeCounts();
setModel(activeModel);
setLens(activeLens);
setFact(0);
restartFactCycle();

for (const bar of document.querySelectorAll('[data-bar]')) {
  bar.classList.add('drawn');
}
