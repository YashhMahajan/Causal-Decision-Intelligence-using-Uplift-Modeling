(() => {
const { low, $, $$, esc, C, SERIES, f, lift, api, qs, msg, errBox, chips, onChips, VERDICT, verdictTag, shareChart, groupChart, kpi, whisker, jobView, follow, refresh, S } = DP;
const form = {}; let picked = [], repaint = () => {};
DP.root.addEventListener('dp-resize', () => S.screen === 'models' && repaint());

const ci = q => `<span class="num">${f.per1k(q.value)}</span><small class="num">${f.per1k(q.lo)} to ${f.per1k(q.hi)}</small>`;
const setup = r => r.outcome + '|' + r.contrast;

async function render(box, d, live) {
  const fm = form[d.id] ||= { outcome: d.primary, contrast: d.contrasts[0].id, learner: 'T', mode: d.quick ? 'quick' : 'full' };
  const name = (k, id) => d[k].find(x => x.id === id).label;
  box.innerHTML = `<div class="bgrid">
    <div class="bcard"><h3>Train a model</h3><p class="cap">It learns from the training customers only. The held-out customers are only used to measure it.</p><div class="form">
      ${chips('mO', d.outcomes.map(o => [o.id, o.label]), fm.outcome, 'Result to change')}
      ${d.contrasts.length > 1 ? chips('mC', d.contrasts.map(o => [o.id, o.label]), fm.contrast, 'Comparison') : ''}
      <div class="fld"><span class="flabel" id="mLL">Method</span><div class="seg" id="mL" role="radiogroup" aria-labelledby="mLL">${S.cat.learners.map(l => `<button type="button" role="radio" data-l="${l.id}" aria-checked="${l.id === fm.learner}">${l.id}-learner</button>`).join('')}</div><small id="mB"></small></div>
      ${d.quick ? chips('mM', [['quick', 'Quick: sample of 60,000'], ['full', 'Full training set']], fm.mode, 'Training size') + '<p class="note" style="margin:0">Quick mode trains on a random sample, so its results are rougher. Both are tested on every held-out customer.</p>' : ''}
      <div class="btns"><button class="run" id="mGo" type="button">Train model</button></div></div></div>
    <div class="bcard"><h3>Progress</h3><div id="mJob" aria-live="polite"><p class="cap">Nothing is running. Steps and timings appear here.</p></div></div>
    <div class="bcard wide"><h3>Saved models</h3><p class="cap">Extra results per 1,000 customers, compared with picking people at random. Choose between models on the validation column. The held-out column is the final check.</p><div id="mRuns"></div></div>
    </div><div id="mDetail"></div>`;
  const blurb = () => $('#mB').textContent = S.cat.learners.find(l => l.id === fm.learner).blurb; blurb();
  onChips('mO', v => fm.outcome = v); onChips('mC', v => fm.contrast = v); onChips('mM', v => fm.mode = v);
  const pickL = v => { fm.learner = v; $$('#mL button').forEach(b => b.setAttribute('aria-checked', b.dataset.l === v)); blurb(); };
  $('#mL').onclick = e => { const b = e.target.closest('[data-l]'); if (b) pickL(b.dataset.l); };
  $('#mL').onkeydown = e => { const i = 'STX'.indexOf(fm.learner); if (/Arrow(Left|Right)/.test(e.key)) { pickL('STX'[(i + (e.key === 'ArrowRight' ? 1 : 2)) % 3]); $('#mL [aria-checked=true]').focus(); } };

  let runs = [];
  async function table(select) {
    runs = (await api('runs?' + qs({ dataset: d.id }))).runs; if (!live()) return;
    if (!runs.length) { $('#mRuns').innerHTML = '<p class="loading">No models yet. Train one above and it will be listed here.</p>'; $('#mDetail').innerHTML = ''; return; }
    picked = picked.filter(id => runs.some(r => r.id === id));
    if (select) picked = [select]; if (!picked.length) picked = [(runs.find(r => r.active) || runs[0]).id];
    draw(); detail();
  }
  function draw() {
    const base = runs.find(r => r.id === picked[0]);
    $('#mRuns').innerHTML = `<div class="tblwrap"><table class="tbl"><thead><tr><th>Show</th><th>Model</th><th>Result and comparison</th><th class="r">Validation</th><th class="r">Held-out</th><th>Verdict</th><th></th></tr></thead><tbody>
      ${runs.map(r => { const on = picked.includes(r.id), same = setup(r) === setup(base); return `<tr class="${on ? 'sel' : ''}"><td><input type="checkbox" data-show="${r.id}" ${on ? 'checked' : ''} aria-label="Show version ${r.version} in the charts" style="width:20px;height:20px"></td>
        <td><b>v${r.version} · ${r.learner}-learner</b><small>${f.when(r.created)}${r.mode === 'quick' ? ' · quick mode' : ''}</small></td><td>${esc(name('outcomes', r.outcome))}<small>${esc(name('contrasts', r.contrast))}${same ? '' : ' · different setup'}</small></td>
        <td class="r">${ci(r.val_qini)}</td><td class="r">${ci(r.qini)}</td><td>${verdictTag(r.verdict)}</td>
        <td class="r">${r.active ? '<span class="dtag best">Active</span>' : `<button type="button" class="btn" data-use="${r.id}">Use this</button>`}</td></tr>`; }).join('')}</tbody></table></div>
      ${runs.length > 3 ? `<p class="note">${runs.length} models have been tested on the same held-out customers. The more you try, the more the best held-out figure flatters itself.</p>` : ''}`;
  }
  $('#mRuns').onchange = e => {
    const id = e.target.dataset.show; if (!id) return; const r = runs.find(x => x.id === id);
    if (!e.target.checked) picked = picked.filter(x => x !== id);
    else if (!picked.length || setup(runs.find(x => x.id === picked[0])) !== setup(r)) picked = [id];   // curves only compare within one setup
    else picked = [...picked, id].slice(-3);
    if (!picked.length) picked = [id];
    draw(); detail();
  };
  $('#mRuns').onclick = async e => {
    const id = e.target.dataset.use; if (!id) return; e.target.disabled = true;
    try { await api('activate', { id }); await refresh(); await table(); } catch (x) { $('#mRuns').insertAdjacentHTML('afterbegin', errBox(x)); }
  };

  async function detail() {
    const want = picked.join(), rs = await Promise.all(picked.map(id => api('run?' + qs({ id })))).catch(e => { $('#mDetail').innerHTML = errBox(e); });
    if (!rs || !live() || want !== picked.join()) return;
    const r = rs[0], c = r.config, m = r.metrics, kind = c.outcome_kind, u = m.uplift_at.find(x => x.k === 20), L = (v, n) => lift(v, kind, d.currency, n), p = m.arm_policy;
    const say = { beats: ['ok', 'This ranking beats random targeting on held-out customers: the whole 95% range is above zero.'], worse: ['bad', 'This ranking does worse than picking customers at random. Don’t use it to target.'],
      unproven: ['warn', 'This model is not shown to beat random targeting. Its 95% range includes zero, so the ranking may be no better than chance.'] }[m.verdict];
    $('#mDetail').innerHTML = `<div class="bgrid"><div class="bcard wide"><h3>v${c.version} · ${c.learner}-learner on held-out customers</h3><p class="cap">${esc(name('outcomes', c.outcome))}, ${esc(low(name('contrasts', c.contrast)))}. Trained on ${f.int(c.n_train)}${c.mode === 'quick' ? ` sampled from ${f.int(c.n_train_total)} (quick mode)` : ''}, measured on ${f.int(m.n)}.</p>
        ${m.flat ? msg('bad', 'The model gives every customer the same lift, so it can’t rank anyone. Try the T or X method.') : msg(say[0], say[1])}${r.warnings.map(w => msg('warn', esc(w))).join('')}
        <div class="kpis">${kpi('Qini, per 1,000', f.per1k(m.qini.value), `95% range ${f.per1k(m.qini.lo)} to ${f.per1k(m.qini.hi)}. Random is 0.`)}
          ${kpi('AUUC, per 1,000', f.per1k(m.auuc.value), `95% range ${f.per1k(m.auuc.lo)} to ${f.per1k(m.auuc.hi)}. Random is ${f.per1k(m.auuc.random)}.`)}
          ${kpi('Lift in the top 20%', L(u.value), `95% range ${L(u.lo)} to ${L(u.hi)}. Random gives ${L(u.random)}.`)}
          ${kpi('Average predicted lift', L(m.mean_predicted), `The experiment measured ${L(m.ate.lo)} to ${L(m.ate.hi)}. ${m.calibrated ? 'They agree.' : 'They disagree, so treat the size of each estimate with care.'}`)}</div></div>
      <div class="bcard"><h3>Extra results as more customers are contacted</h3><p class="cap">Per 1,000 customers. A useful ranking bows above the dashed line.</p><div class="plot" id="mQ"></div></div>
      <div class="bcard"><h3>Lift by predicted group</h3><p class="cap">A useful ranking slopes down from left to right.</p><div class="plot" id="mD"></div></div>
      ${p ? `<div class="bcard wide"><h3>Does choosing an email per customer pay off?</h3><p class="cap">Average lift if everyone gets the email each policy picks, measured on held-out customers.</p>
        ${msg(p.gain.lo > 0 ? 'ok' : p.gain.hi < 0 ? 'bad' : 'warn', p.gain.lo > 0 ? `Choosing per customer beats sending everyone the ${esc(low(p.default_name))}.` : p.gain.hi < 0 ? `Sending everyone the ${esc(low(p.default_name))} works better.` : `Choosing per customer is not shown to beat sending everyone the ${esc(low(p.default_name))}.`)}
        <div class="tblwrap"><table class="tbl"><thead><tr><th>Policy</th><th class="r">Lift</th><th class="r">95% range</th><th style="width:40%"></th></tr></thead><tbody>${(() => { const rows = [['Model picks the email', p.policy], ...p.fixed.map(x => [x.name + ' to everyone', x])], hi = Math.max(0, ...rows.map(x => x[1].hi)), lo = Math.min(0, ...rows.map(x => x[1].lo));
          return rows.map(([n, x]) => `<tr><td>${esc(n)}</td><td class="r num">${L(x.value)}</td><td class="r num">${L(x.lo)} to ${L(x.hi)}</td><td>${whisker({ v: x.value, lo: x.lo, hi: x.hi }, lo, hi)}</td></tr>`).join(''); })()}</tbody></table></div>
        <p class="note">The model picks ${Object.entries(p.share).map(([n, s]) => `${esc(low(n))} for ${f.pct(s, 0)}`).join(' and ')} of customers.</p></div>` : ''}
      <div class="bcard wide"><h3>All figures</h3><div class="tblwrap"><table class="tbl"><thead><tr><th>Share contacted</th><th class="r">Lift</th><th class="r">95% range</th><th class="r">Gain over random</th><th class="r">95% range</th></tr></thead><tbody>${m.uplift_at.map(x => `<tr><td>Top ${x.k}%</td><td class="r num">${L(x.value)}</td><td class="r num">${L(x.lo)} to ${L(x.hi)}</td><td class="r num">${L(x.gain)}</td><td class="r num">${L(x.gain_lo)} to ${L(x.gain_hi)}</td></tr>`).join('')}</tbody></table></div>
        <p class="note">Ranges come from ${m.n_boot} resamples of the held-out customers. They don’t include the effect of retraining. Run ${esc(c.id)}, data fingerprint ${esc(c.data_hash)}, seed ${c.seed}.</p></div></div>`;
    repaint = () => {
      const k = v => v.map(x => x * 1000), many = rs.length > 1;
      shareChart($('#mQ'), { label: 'Extra results per 1,000 customers by share contacted', xlabel: 'Share of customers contacted', yf: v => f.money(v), tf: v => v.toFixed(2),
        series: [...rs.map((x, i) => ({ name: `v${x.config.version} ${x.config.learner}-learner`, color: SERIES[i], v: k(x.metrics.curve), ...(many ? {} : { lo: k(x.metrics.curve_lo), hi: k(x.metrics.curve_hi) }) })), { name: 'Random targeting', color: C.ink, dash: true, v: Array.from({ length: 101 }, (_, i) => m.curve[100] * 10 * i) }] });
      groupChart($('#mD'), m.deciles, { yf: v => kind === 'amount' ? f.money(v, d.currency) : f.pct(v, 1), tf: v => L(v) });
    };
    repaint();
  }

  async function watch(job) {
    const b = $('#mGo'); if (b) b.disabled = true;
    try {
      const j = await follow(job, x => { if (live()) $('#mJob').innerHTML = jobView(x); });
      if (!live()) return;
      if (j.state === 'error') $('#mJob').insertAdjacentHTML('beforeend', msg('bad', esc(j.error)));
      if (j.state === 'cancelled') $('#mJob').insertAdjacentHTML('beforeend', msg('warn', 'Cancelled. Nothing was saved.'));
      if (j.state === 'done') { await refresh(); await table(j.result.id); }
    } catch (e) { if (live()) $('#mJob').innerHTML = errBox(e); }
    if (live()) $('#mGo').disabled = false;
  }
  $('#mGo').onclick = async () => { $('#mGo').disabled = true; try { watch(await api('train', { dataset: d.id, ...fm })); } catch (e) { $('#mJob').innerHTML = errBox(e); $('#mGo').disabled = false; } };
  const running = S.cat.jobs.find(j => j.config.dataset === d.id); if (running) watch(running);
  await table();
}
DP.screen('models', 'Model Lab', 'Train, compare and choose a model', render, { intro: 'Train a model that estimates how much contact changes each customer, then check whether its ranking beats picking people at random.' });
})();
