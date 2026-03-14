
/* ─── CampusInsight AI — Global Script ─── */

// ── Range sliders ──────────────────────────
document.querySelectorAll('.field-range').forEach(r => {
  const display = r.closest('.range-row')?.querySelector('.range-val');
  if (display) {
    display.textContent = r.value;
    r.addEventListener('input', () => { display.textContent = r.value; });
  }
});

// ── Animated counter ───────────────────────
function animCount(el, from, to, duration = 900, suffix = '') {
  const startTime = performance.now();
  const diff = to - from;
  function step(now) {
    const t = Math.min((now - startTime) / duration, 1);
    const ease = 1 - Math.pow(1 - t, 3);
    const val = from + diff * ease;
    el.textContent = Number.isInteger(to) ? Math.round(val) + suffix : val.toFixed(1) + suffix;
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

// ── Loading button ─────────────────────────
function btnLoading(btn, text = 'Analyzing') {
  btn.disabled = true;
  btn.dataset.orig = btn.innerHTML;
  btn.innerHTML = `<span class="spinner"></span> ${text}…`;
}

function btnReset(btn) {
  btn.disabled = false;
  btn.innerHTML = btn.dataset.orig || btn.innerHTML;
}

// ── Generic POST predict ───────────────────
async function doPrediction(endpoint, payload, onSuccess, btn) {
  btnLoading(btn);
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    btnReset(btn);
    if (data.success) {
      onSuccess(data);
    } else {
      showError(data.error || 'Prediction failed.');
    }
  } catch (err) {
    btnReset(btn);
    showError('Network error: ' + err.message);
  }
}

function showError(msg) {
  const el = document.getElementById('error-toast');
  if (el) { el.textContent = msg; el.style.display = 'block'; setTimeout(() => el.style.display = 'none', 4000); }
  else console.error(msg);
}

// ── Reveal result panel ────────────────────
function showResult() {
  const empty   = document.getElementById('result-empty');
  const content = document.getElementById('result-content');
  if (empty)   empty.style.display   = 'none';
  if (content) { content.style.display = 'flex'; content.classList.add('show'); }
}

// ── Build recommendation items ─────────────
function buildRecs(items, accentColor = 'var(--cyan)') {
  return items.map(item =>
    `<div class="rec-item">
       <span style="color:${accentColor};font-size:1rem;flex-shrink:0;">›</span>
       <span>${item}</span>
     </div>`
  ).join('');
}

// ── Probability bars ───────────────────────
function buildProbBars(probs) {
  const colorMap = {
    'Low':      'var(--jade)',
    'Medium':   'var(--amber)',
    'High':     'var(--rose)',
    'Critical': 'var(--violet)'
  };
  return Object.entries(probs).map(([label, pct]) => `
    <div class="prob-row">
      <div class="prob-header">
        <span class="prob-label" style="color:${colorMap[label] || 'var(--text)'}">${label}</span>
        <span class="prob-pct">${pct}%</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:${pct}%;background:${colorMap[label] || 'var(--cyan)'}"></div>
      </div>
    </div>
  `).join('');
}

// ── Page fade-in ───────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.body.style.opacity = 0;
  document.body.style.transition = 'opacity 0.4s ease';
  requestAnimationFrame(() => { document.body.style.opacity = 1; });
});
