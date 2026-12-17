(() => {
const { low, goal, $, esc, C, f, lift, level, api, qs, url, msg, errBox, kpi, whisker, loading } = DP;
let seed = 1;

async function render(box, d, live) {
  const [sc, run] = await Promise.all([api('schema?' + qs({ dataset: d.id })), api('run?' + qs({ id: d.active }))]); if (!live()) return;
  const kind = run.config.outcome_kind, L = v => lift(v, kind, d.currency), res = goal(d.outcomes.find(o => o.id === run.config.outcome));
  let cur = {}, hidden = {}, who = null, token = 0, timer = 0;
  const input = x => {
    const id = 'w_' + x.id, hint = x.help || (sc.ranges[x.id] ? `Training range ${sc.ranges[x.id].map(v => v.toLocaleString('en-US', { maximumFractionDigits: 0 })).join(' to ')}` : '');
    const opt = x.type === 'choice' ? x.choices.map(c => [c, x.names?.[c] || c]) : [['1', 'Yes'], ['0', 'No']];
    return `<div class="fld"><label for="${id}">${esc(x.label)}</label>${x.type === 'choice' || x.type === 'flag'
      ? `<select id="${id}" data-f="${x.id}">${x.required ? '' : '<option value="">Not known</option>'}${opt.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('')}</select>`
      : `<input id="${id}" data-f="${x.id}" type="${x.type === 'date' ? 'date' : 'number'}" ${x.type === 'date' ? `max="${x.max || ''}"` : `step="${x.type === 'int' ? 1 : 'any'}"`}>`}${hint ? `<small>${esc(hint)}</small>` : ''}</div>`;
  };
  box.innerHTML = `<div class="bgrid"><div class="bcard"><h3>One customer</h3><p class="cap" id="wWho"></p><div class="form"><div class="row2">${sc.fields.map(input).join('')}</div>
      ${sc.n_other ? `<p class="note" style="margin:0">${sc.n_other} more purchase-history fields stay as they are for the loaded customer.</p>` : ''}
      <div class="btns"><button type="button" class="btn" id="wNext">Load another held-out customer</button><button type="button" class="btn" id="wReset">Undo changes</button></div></div></div>
    <div class="bcard"><h3>Estimated effect of contact</h3><div id="wOut" aria-live="polite">${loading('Scoring')}</div></div>
    <div class="bcard wide"><h3>Score a file</h3><p class="cap">CSV with one customer per row and these columns: ${sc.columns.slice(0, 8).map(esc).join(', ')}${sc.columns.length > 8 ? ` and ${sc.columns.length - 8} more` : ''}. Add customer_id to keep track of people. Up to 200,000 rows. The file stays on this computer.</p>
      <label class="drop" id="uDrop"><input type="file" id="uFile" accept=".csv,text/csv"><b>Choose a CSV file</b> or drop it here</label>
      <div class="btns" style="margin-top:12px"><a class="btn" href="${url('template.csv', { dataset: d.id })}" download>Download a template with 25 real rows</a></div><div id="uOut" style="margin-top:16px" aria-live="polite"></div></div></div>`;

  const fill = v => sc.fields.forEach(x => $('#w_' + x.id).value = v[x.id] ?? '');
  async function score() {
    const my = ++token; $('#wOut').classList.add('busy');
    const vals = { ...hidden }; sc.fields.forEach(x => { const v = $('#w_' + x.id).value; vals[x.id] = v === '' ? null : v; });
    try {
      const r = await api('whatif', { dataset: d.id, values: vals }); if (my !== token || !live()) return;
      const e = r.evidence, hi = Math.max(0, e.hi, r.tau), lo = Math.min(0, e.lo, r.tau), mx = Math.max(r.p0, r.p1, 1e-9) * 1.1;
      const bar = (t, v, c) => `<div class="bar" style="grid-template-columns:110px 1fr 64px"><span>${t}</span><div class="track"><div class="fill" style="width:${Math.max(0, v) / mx * 100}%;background:${c}"></div></div><span>${level(v, kind, d.currency)}</span></div>`;
      $('#wOut').innerHTML = `${r.warning ? msg('warn', esc(r.warning[0].toUpperCase() + r.warning.slice(1)) + '. The estimate is a guess outside what the model has seen.') : ''}
        <div class="big-lift" style="color:${r.tau >= 0 ? '#08785f' : '#c4411f'}">${L(r.tau)}</div><p class="cap">Estimated change in ${esc(res)} from ${esc(low(r.arm))}. Higher than ${f.pct(r.percentile, 0)} of held-out customers.</p>
        ${bar('Not contacted', r.p0, C.slate)}${bar('Contacted', r.p1, C.green)}
        ${r.arms.length > 1 ? `<p class="note">By email: ${r.arms.map(a => `${esc(low(a.name))} ${L(a.tau)}`).join(', ')}.</p>` : ''}
        <div class="outcome"><div class="label">What happened to similar customers</div>${whisker({ v: e.obs, lo: e.lo, hi: e.hi }, lo, hi)}
        <p class="note" style="margin-top:4px">Among the ${f.int(e.n)} held-out customers in score group ${e.group} of ${e.of}, contact changed ${esc(res)} by ${L(e.obs)} (95% range ${L(e.lo)} to ${L(e.hi)}).</p></div>
        <p class="note">This is an estimate, not a proven effect on one person. Nobody can be both contacted and not contacted.${run.metrics.verdict === 'beats' ? '' : ' The active model is also not shown to beat random targeting.'}</p>`;
    } catch (x) { if (my === token && live()) $('#wOut').innerHTML = errBox(x); }
    if (my === token && live()) $('#wOut').classList.remove('busy');
  }
  async function load() {
    try { const r = await api('example?' + qs({ dataset: d.id, seed: seed })); if (!live()) return; cur = r.values; who = r.customer_id; hidden = { ...cur }; $('#wWho').textContent = `Held-out customer ${who}. Change any value to see the estimate move.`; fill(cur); await score(); }
    catch (x) { if (live()) $('#wOut').innerHTML = errBox(x); }
  }
  box.querySelector('.form').addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(score, 160); });
  $('#wNext').onclick = () => { seed++; load(); }; $('#wReset').onclick = () => { fill(cur); score(); };

  async function upload(file) {
    const o = $('#uOut'); if (!file) return;
    if (file.size > 60 * 1024 * 1024) { o.innerHTML = msg('bad', 'The file is larger than 60 MB. Split it and upload the parts.'); return; }
    o.innerHTML = loading(`Checking and scoring ${esc(file.name)}`);
    try {
      const r = await api('score?' + qs({ dataset: d.id, name: file.name }), file, true), m = r.meta; if (!live()) return;
      o.innerHTML = `${m.rejected ? msg(m.scored ? 'warn' : 'bad', `${f.int(m.rejected)} of ${f.int(m.rows)} rows were not scored because of the problems below.`) : msg('ok', `All ${f.int(m.rows)} rows were scored.`)}${m.notes.map(n => msg('warn', esc(n))).join('')}
        <div class="kpis">${kpi('Scored', f.int(m.scored), `with model v${m.version}`)}${kpi('Average estimated lift', L(m.mean_lift))}${kpi('Estimated to respond', f.pct(m.share_positive), 'share with a lift above zero')}${kpi('Unusual values', f.int(m.warned), 'scored, but see the warning column')}</div>
        ${r.errors.length ? `<h3 style="margin-top:20px">Rows to fix${m.rejected > r.errors.length ? ` (first ${r.errors.length})` : ''}</h3><div class="tblwrap"><table class="tbl"><thead><tr><th>File row</th><th>Customer</th><th>Problem</th></tr></thead><tbody>${r.errors.map(x => `<tr><td class="num">${x.row}</td><td>${esc(x.customer_id)}</td><td>${esc(x.error)}</td></tr>`).join('')}</tbody></table></div>` : ''}
        ${r.preview.length ? `<h3 style="margin-top:20px">Highest estimated lift</h3><div class="tblwrap"><table class="tbl"><thead><tr><th>Customer</th><th class="r">Not contacted</th><th class="r">Contacted</th><th class="r">Estimated lift</th><th>Contact</th></tr></thead><tbody>${r.preview.map(x => `<tr><td>${esc(x.customer_id)}</td><td class="r num">${level(x.predicted_without_contact, kind, d.currency)}</td><td class="r num">${level(x.predicted_with_contact, kind, d.currency)}</td><td class="r num">${L(x.estimated_lift)}</td><td>${esc(x.recommended_contact)}</td></tr>`).join('')}</tbody></table></div>` : ''}
        <div class="btns" style="margin-top:16px"><a class="btn" href="${url('scores.csv', { id: m.id })}" download>Download all scores</a>${m.scored ? '<button type="button" class="btn" data-go="target">Plan a campaign with this file</button>' : ''}</div>`;
      DP.lastScore = m.id;
    } catch (x) { if (live()) o.innerHTML = errBox(x); }
    $('#uFile') && ($('#uFile').value = '');
  }
  $('#uFile').onchange = e => upload(e.target.files[0]);
  const dz = $('#uDrop');
  ['dragover', 'dragleave', 'drop'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.toggle('over', t === 'dragover'); if (t === 'drop') upload(e.dataTransfer.files[0]); }));
  await load();
}
DP.screen('score', 'Scoring', 'Try one customer, or score a file', render, { needsModel: true, intro: 'Estimate how much contact would change a customer, using the active model. Use it on one person or a whole file.' });
})();
