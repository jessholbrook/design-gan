// New-run form: POST /api/runs, then redirect to the new run detail page.
// When the server gates runs with DESIGN_GAN_START_TOKEN, the form carries
// a token field; we cache the value in localStorage so returning visitors
// don't have to paste it every time. The kind selector toggles the brief
// placeholder text and reveals conversation-only fields.
(() => {
  const form = document.getElementById('new-run-form');
  if (!form) return;
  const status = document.getElementById('new-run-status');
  const TOKEN_KEY = 'design_gan_start_token';
  const tokenInput = form.querySelector('input[name="token"]');
  if (tokenInput) {
    const cached = localStorage.getItem(TOKEN_KEY);
    if (cached) tokenInput.value = cached;
  }

  // Kind selector: toggle conversation-only fields + brief placeholder.
  const kindSel = form.querySelector('select[name="kind"]');
  const briefTA = form.querySelector('textarea[name="brief"]');
  const briefTerm = form.querySelector('[data-form-term="brief"]');
  const conversationOnly = form.querySelectorAll('[data-conversation-only]');
  const designOnly = form.querySelectorAll('[data-design-only]');
  const briefPlaceholders = {
    design: 'A landing page for a weekend cycling tour in rural Vermont.',
    conversation: "How do I make cold brew coffee at home?",
  };
  function applyKind() {
    const kind = kindSel ? kindSel.value : 'design';
    if (briefTA) briefTA.placeholder = briefPlaceholders[kind] || '';
    if (briefTerm) {
      briefTerm.textContent = kind === 'conversation' ? 'Goal' : 'Brief';
    }
    conversationOnly.forEach((el) => {
      if (kind === 'conversation') el.removeAttribute('hidden');
      else el.setAttribute('hidden', '');
    });
    designOnly.forEach((el) => {
      if (kind === 'design') el.removeAttribute('hidden');
      else el.setAttribute('hidden', '');
    });
  }
  // "Start a run" links here; a folded form must open to be useful.
  const panel = document.getElementById('start-run');
  function openFromHash() {
    if (window.location.hash !== '#start-run' || !panel) return;
    panel.open = true;
    panel.scrollIntoView();
    if (briefTA) briefTA.focus({ preventScroll: true });
  }
  window.addEventListener('hashchange', openFromHash);
  document.querySelectorAll('a[href="#start-run"]').forEach((link) => {
    // Clicking again with the hash already set fires no hashchange.
    link.addEventListener('click', () => setTimeout(openFromHash));
  });
  openFromHash();
  // An invalid field inside closed settings cannot be focused by the browser.
  form.addEventListener('invalid', (e) => {
    const settings = e.target.closest('details.advanced-settings');
    if (settings) settings.open = true;
  }, true);

  if (kindSel) {
    kindSel.addEventListener('change', applyKind);
    applyKind();
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const fd = new FormData(form);
    const kind = fd.get('kind') || 'design';
    const body = {
      brief: fd.get('brief'),
      max_iters: Number(fd.get('max_iters')),
      patience: Number(fd.get('patience')),
      tolerance: Number(fd.get('tolerance')),
      model: fd.get('model') || null,
      kind,
    };
    if (kind === 'conversation') {
      body.max_conversation_turns = Number(fd.get('max_conversation_turns')) || 5;
    } else {
      body.design_domain = fd.get('design_domain') || 'landing-page';
      body.evaluation_trials = Number(fd.get('evaluation_trials')) || 5;
      body.promotion_alpha = Number(fd.get('promotion_alpha')) || 0.05;
      body.optimization_key = fd.get('optimization_key') || null;
    }
    const token = fd.get('token');
    if (token) {
      body.token = token;
      localStorage.setItem(TOKEN_KEY, token);
    }
    const btn = form.querySelector('button');
    btn.disabled = true;
    status.classList.add('is-loading');
    status.textContent = 'Starting run';
    try {
      const res = await fetch('/api/runs', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        if (res.status === 401) {
          localStorage.removeItem(TOKEN_KEY);
          throw new Error(
            "that start token didn't work. It is the password for starting runs, " +
            'not a Fly token or an Anthropic API key.'
          );
        }
        throw new Error(await res.text());
      }
      const { run_id } = await res.json();
      window.location.href = `/runs/${run_id}`;
    } catch (err) {
      status.classList.remove('is-loading');
      status.textContent = 'error: ' + err.message;
      btn.disabled = false;
    }
  });
})();

// Run detail: render the score chart from rendered iteration cards, then
// open an SSE stream to append live updates while the run is running.
(() => {
  const runId = document.body.dataset.runId;
  if (!runId) return;

  const grid = document.getElementById('iter-grid');
  const chartEl = document.getElementById('score-chart');
  const statBest = document.getElementById('stat-best-score');
  const statBestIter = document.getElementById('stat-best-iter');
  const statCount = document.getElementById('stat-iter-count');

  // Pull seed data out of the already-rendered iteration cards.
  function readIters() {
    return Array.from(grid.querySelectorAll('.iter-card')).map((card) => {
      const num = Number(card.dataset.iter);
      const composite = Number(card.dataset.score);
      const sus = Number(card.dataset.sus);
      const eligible = card.dataset.eligible !== '0';
      return { iter: num, composite, sus, eligible };
    });
  }

  // Solid = primary metric (task completion for v2 design); dashed = SUS/CUS diagnostic.
  function renderChart(iters) {
    chartEl.parentElement.hidden = !iters.length;
    if (!iters.length) {
      chartEl.innerHTML = '';
      return;
    }
    const W = 800, H = 220, padL = 32, padR = 12, padT = 16, padB = 24;
    const maxIter = Math.max(iters.length, 5);
    const x = (i) => padL + ((i - 1) / Math.max(1, maxIter - 1)) * (W - padL - padR);
    const y = (v) => padT + (1 - v / 100) * (H - padT - padB);

    const gridLines = [0, 25, 50, 75, 100].map((v) =>
      `<line class="grid-line" x1="${padL}" y1="${y(v)}" x2="${W - padR}" y2="${y(v)}" />
       <text class="axis-label" x="4" y="${y(v) + 3}">${v}</text>`
    ).join('');

    const pointsCompo = iters.map((it) => `${x(it.iter)},${y(it.composite)}`).join(' ');
    const pointsSus = iters.map((it) => `${x(it.iter)},${y(it.sus)}`).join(' ');
    const dots = iters.map((it) =>
      `<circle class="point" cx="${x(it.iter)}" cy="${y(it.composite)}" r="3" />`
    ).join('');

    chartEl.innerHTML = `
      ${gridLines}
      <polyline class="line-sus" points="${pointsSus}" />
      <polyline class="line-composite" points="${pointsCompo}" />
      ${dots}
    `;
  }

  function updateSummary(iters) {
    if (!iters.length) return;
    const promotable = iters.filter((it) => it.eligible);
    if (!promotable.length) {
      statBest.textContent = '—';
      statBest.className = 'score-none';
      statBestIter.textContent = '—';
      statCount.textContent = iters.length;
      return;
    }
    let bestIter = promotable[0], best = promotable[0].composite;
    for (const it of promotable) {
      if (it.composite > best) {
        best = it.composite;
        bestIter = it;
      }
    }
    statBest.textContent = best.toFixed(0);
    statBest.className = best >= 80 ? 'score-good' : best >= 60 ? 'score-ok' : 'score-bad';
    statBestIter.textContent = bestIter.iter;
    statCount.textContent = iters.length;
  }

  // Initial render from server-rendered cards.
  let iters = readIters();
  renderChart(iters);

  if (document.body.dataset.running !== '1') return;

  // Live progress indicator helpers.
  const progressEl = document.getElementById('progress-indicator');
  const progressTitle = document.getElementById('progress-title');
  const progressText = document.getElementById('progress-text');
  const progressElapsed = document.getElementById('progress-elapsed');
  const progressPercent = document.getElementById('progress-percent');
  const progressTrack = document.getElementById('progress-track');
  const progressBar = document.getElementById('progress-bar');
  const progressSteps = Array.from(document.querySelectorAll('.progress-step'));
  const maxIters = Number(progressEl?.dataset.maxIters) || 0;
  let phaseStartedAt = Number(progressEl?.dataset.phaseStartedAt) * 1000 || 0;
  const phases = ['generating', 'rendering', 'evaluating', 'critiquing'];
  const phaseLabels = {
    generating: 'Generating candidate',
    rendering: 'Rendering in browser',
    evaluating: 'Evaluating frozen tasks',
    critiquing: 'Critiquing the result',
  };
  function elapsedLabel(elapsedSeconds) {
    if (elapsedSeconds < 60) return 'Stage active for less than a minute';
    const minutes = Math.floor(elapsedSeconds / 60);
    if (minutes < 60) return `Stage active for ${minutes}m`;
    return `Stage active for ${Math.floor(minutes / 60)}h ${minutes % 60}m`;
  }
  function updateElapsed() {
    if (!progressEl || !progressElapsed || !phaseStartedAt) return;
    const elapsedSeconds = Math.max(0, Math.floor((Date.now() - phaseStartedAt) / 1000));
    progressElapsed.textContent = elapsedLabel(elapsedSeconds);
    progressEl.classList.toggle('is-delayed', elapsedSeconds >= 120);
  }
  function setProgress(iter, phase, startedAt) {
    if (!progressEl) return;
    if (iter && phase) {
      const phaseIndex = Math.max(0, phases.indexOf(phase));
      const completed = Math.max(0, iter - 1) + (phaseIndex + 1) / phases.length;
      const percent = maxIters
        ? Math.min(99, Math.max(1, Math.round((completed / maxIters) * 100)))
        : 0;
      const iterationText = maxIters ? `Iteration ${iter} of ${maxIters}` : `Iteration ${iter}`;
      const meta = `${iterationText} · stage ${phaseIndex + 1} of ${phases.length}`;
      const title = phaseLabels[phase] || phase;
      phaseStartedAt = Number(startedAt) * 1000 || Date.now();
      progressEl.dataset.phaseStartedAt = String(Number(startedAt) || Date.now() / 1000);
      progressEl.style.display = 'grid';
      progressEl.classList.remove('is-reconnecting');
      progressTitle.textContent = title;
      progressText.textContent = meta;
      progressPercent.textContent = `${percent}%`;
      progressBar.style.width = `${percent}%`;
      progressTrack.setAttribute('aria-valuenow', String(percent));
      progressTrack.setAttribute('aria-valuetext', `${meta}: ${title}`);
      updateElapsed();
      progressSteps.forEach((step, index) => {
        step.classList.toggle('is-complete', index < phaseIndex);
        step.classList.toggle('is-active', index === phaseIndex);
      });
    } else {
      progressEl.style.display = 'none';
    }
  }
  updateElapsed();
  window.setInterval(updateElapsed, 10000);

  // Live updates via SSE — tell the server where we already are.
  const since = iters.length ? iters[iters.length - 1].iter : 0;
  const es = new EventSource(`/runs/${runId}/stream?since=${since}`);
  es.addEventListener('iteration', (e) => {
    const payload = JSON.parse(e.data);
    const it = payload.iter;
    // The server renders the card so initial and streamed evaluations use one
    // formatting path and one escaping boundary.
    grid.insertAdjacentHTML('beforeend', payload.card_html);
    grid.lastElementChild?.classList.add('appearing');
    // Update chart data
    iters.push({
      iter: it.iter,
      composite: it.composite_score,
      sus: it.sus_score,
      eligible: it.promoted,
    });
    renderChart(iters);
    updateSummary(iters);
  });
  es.addEventListener('phase', (e) => {
    const { iter, phase, phase_started_at } = JSON.parse(e.data);
    setProgress(iter, phase, phase_started_at);
  });
  es.addEventListener('done', (e) => {
    const { run, status_label, error_html } = JSON.parse(e.data);
    const badge = document.querySelector('h1 .status');
    if (badge) {
      badge.className = `status status-${run.status}`;
      badge.textContent = status_label || run.status;
    }
    // Escaped by the server, like the iteration cards.
    const errorSlot = document.getElementById('run-error-slot');
    if (errorSlot && error_html) errorSlot.innerHTML = error_html;
    setProgress(null, null);
    es.close();
  });
  es.addEventListener('error', () => {
    // EventSource reconnects automatically; make that transient state visible.
    if (progressEl && es.readyState !== EventSource.CLOSED) {
      progressEl.classList.add('is-reconnecting');
      progressTitle.textContent = 'Reconnecting to live progress';
      progressText.textContent = 'The run continues while the viewer reconnects';
    }
  });
})();
