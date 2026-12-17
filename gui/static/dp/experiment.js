(() => {
const { dot, $, $$, esc, C, f, api, qs, msg, errBox, chips, onChips, kpi, loading, jobView, follow, frame, path, hover, tipRow, S } = DP;
const num = (id, label, v, hint = '', attr = '') => `<div class="fld"><label for="${id}">${label}</label><input id="${id}" type="number" step="any" value="${v}" ${attr}>${hint ? `<small>${hint}</small>` : ''}</div>`;
let paints = {};
DP.root.addEventListener('dp-resize', () => S.screen === 'experiment' && Object.values(paints).forEach(p => p()));

async function render(box, d, live) {
  paints = {};
  const cs = d.contrasts.filter(c => !c.multi), bin = d.outcomes.filter(o => o.kind === 'binary');
  box.innerHTML = `<div class="bgrid"><div class="bcard wide"><h3>How many customers do I need?</h3><p class="cap">For a yes or no result, such as a purchase. Two-sided test of contacted against not contacted.</p>
      <form id="pF" class="form" novalidate>${d.ready ? chips('pB', bin.map(o => [o.id, `${o.label} rate`]), '', `Start from ${esc(d.title)}`) : ''}
      <div class="row2">${num('pBase', 'Rate without contact (%)', 5)}${num('pMde', 'Smallest lift worth finding (points)', 1)}${num('pShare', 'Share contacted (%)', 50)}${num('pPow', 'Chance of finding it (%)', 80, 'Power')}${num('pAl', 'False alarm risk (%)', 5, 'Significance level')}${num('pN', 'Customers you have', '', 'Optional')}</div></form><div id="pOut" style="margin-top:16px" aria-live="polite"></div></div>
    <div class="bcard wide"><h3>Did the split go as planned?</h3><p class="cap">Compares group sizes with the planned split. A mismatch usually means customers were lost or logged wrongly, and the results can’t be trusted.</p><div id="rBody"></div><div id="rOut" style="margin-top:14px" aria-live="polite"></div></div>
    <div class="bcard wide"><h3>Are the two groups alike?</h3><p class="cap">Checks every feature for gaps between contacted and control, then tests whether anything predicts who was contacted.</p>${d.ready ? `${cs.length > 1 ? chips('bC', cs.map(c => [c.id, c.label]), cs[0].id, 'Comparison') : ''}<div class="btns" style="margin-top:14px"><button class="btn" type="button" id="bGo">Check balance</button></div><div id="bOut" style="margin-top:16px" aria-live="polite"></div>` : msg('warn', `${esc(d.title)} has not been prepared. Model Lab shows the commands.`)}</div></div>`;

  /* ---------- sample size */
  let token = 0, timer = 0;
  async function size() {
    const my = ++token, v = id => $('#' + id).value === '' ? null : +$('#' + id).value;
    try {
      const r = await api('samplesize', { baseline: v('pBase') / 100, mde: v('pMde') / 100, share: v('pShare') / 100, power: v('pPow') / 100, alpha: v('pAl') / 100, n: v('pN') }); if (my !== token || !live()) return;
      const h = r.have, pw = v('pPow');
      $('#pOut').innerHTML = `<div class="kpis">${kpi('Customers needed', f.int(r.need.total), `${f.int(r.need.treated)} contacted, ${f.int(r.need.control)} held back`)}${h ? kpi(`Chance with ${f.int(h.n)}`, h.power > .995 ? 'Over 99%' : f.pct(h.power, 0), h.power * 100 >= pw ? 'enough to find this lift' : 'too low: a real lift could easily be missed', h.power * 100 >= pw ? 'good' : 'bad') + kpi('Smallest lift you could find', h.detectable == null ? 'none' : (h.detectable * 100).toFixed(2) + ' pts', `with ${f.int(h.n)} customers at ${pw}% power`) : ''}</div>
        <div class="plot" id="pC" style="margin-top:16px"></div>`;
      paints.p = () => {
        const el = $('#pC'), c = r.curve, top = c.n[c.n.length - 1], fr = frame(el, { h: 230, y: [0, 1], x: [0, top], xt: [0, .25, .5, .75, 1].map(q => [q * top, f.int(q * top)]), yf: x => f.pct(x, 0), xlabel: 'Total customers' });
        el.innerHTML = `<svg class="chart" viewBox="0 0 ${fr.W} ${fr.H}" role="img" aria-label="Chance of finding the lift by number of customers">${fr.base}<line x1="${fr.L}" x2="${fr.W - fr.R}" y1="${fr.Y(pw / 100)}" y2="${fr.Y(pw / 100)}" stroke="${C.ink}" stroke-dasharray="4 4" opacity=".5"/><path d="${path(c.n, c.power, fr.X, fr.Y)}" fill="none" stroke="${C.green}" stroke-width="2.2"/><circle cx="${fr.X(r.need.total)}" cy="${fr.Y(pw / 100)}" r="5" fill="#fff" stroke="${C.ink}" stroke-width="2"/></svg><p class="note" style="margin-top:4px">Chance of finding the lift, by total customers. The dashed line is your ${pw}% target.</p>`;
        hover(el, fr, c.n, i => `<b>${f.int(c.n[i])} customers</b>` + tipRow('Chance', f.pct(c.power[i], 0)));
      }; paints.p();
    } catch (e) { if (my === token && live()) { delete paints.p; $('#pOut').innerHTML = errBox(e); } }
  }
  $('#pF').oninput = () => { clearTimeout(timer); timer = setTimeout(size, 180); }; $('#pF').onsubmit = e => e.preventDefault();
  onChips('pB', async o => { try { const r = await api('segments?' + qs({ dataset: d.id, outcome: o, contrast: cs[0].id })), x = r.overall; $('#pBase').value = +(x.control * 100).toFixed(3); $('#pMde').value = +(x.lift * 100).toFixed(3); $('#pShare').value = Math.round(x.n_treated / (x.n_treated + x.n_control) * 100); $('#pN').value = x.n_treated + x.n_control; size(); } catch (e) { $('#pOut').innerHTML = errBox(e); } });

  /* ---------- sample ratio */
  let g = [['Contacted', 5000, 1], ['Control', 5000, 1]], src = 'Example sizes. Replace them with your own.';
  if (d.ready) try { const a = await api('armcounts?' + qs({ dataset: d.id })); if (!live()) return; g = a.names.map((n, i) => [n, a.counts[i], a.ratio[i]]);
    src = `Filled in with the real group sizes of ${d.title}.` + (d.id === 'lenta' ? ' Its planned split is not published, so 1 to 3 is inferred from the data.' : ' Edit them to check your own experiment.'); } catch { /* keep the labelled example */ }
  function groups() {
    $('#rBody').innerHTML = `<p class="note" style="margin:0 0 10px">${esc(src)}</p><div class="tblwrap"><table class="tbl"><thead><tr><th>Group</th><th>Customers</th><th>Planned share</th><th></th></tr></thead><tbody>${g.map((x, i) => `<tr><td>${esc(x[0])}</td><td class="fld"><input type="number" min="0" step="1" data-g="${i}" data-c="1" value="${x[1]}" aria-label="Customers in ${esc(x[0])}"></td><td class="fld"><input type="number" min="0" step="any" data-g="${i}" data-c="2" value="${x[2]}" aria-label="Planned share for ${esc(x[0])}"></td><td>${g.length > 2 ? `<button type="button" class="linkbtn" data-rm="${i}" aria-label="Remove ${esc(x[0])}">Remove</button>` : ''}</td></tr>`).join('')}</tbody></table></div><div class="btns" style="margin-top:12px"><button type="button" class="btn" id="rGo">Check the split</button><button type="button" class="btn" id="rAdd" ${g.length > 5 ? 'disabled' : ''}>Add a group</button></div>`;
    $('#rAdd').onclick = () => { g.push([`Group ${g.length + 1}`, 0, 1]); groups(); }; $('#rGo').onclick = ratio;
  }
  $('#rBody').oninput = e => { const t = e.target; if (t.dataset.g) g[t.dataset.g][t.dataset.c] = t.value; }; $('#rBody').onclick = e => { const i = e.target.dataset.rm; if (i != null) { g.splice(i, 1); groups(); } };
  async function ratio() {
    try { if (g.some(x => x[1] === '' || x[2] === '')) throw new Error('Enter a number for every group size and planned share');
      const r = await api('srm', { counts: g.map(x => x[1]), ratio: g.map(x => x[2]) });
      $('#rOut').innerHTML = msg(r.mismatch ? 'bad' : 'ok', r.mismatch ? `Mismatch. A gap this large would almost never happen by chance (p ${f.p(r.p)}). Find the cause before reading any results.` : `No sign of a problem. Gaps this size are normal (p ${f.p(r.p)}, alarm below ${r.alpha}).`) + `<p class="note">Expected ${r.expected.map(f.int).join(', ')}. Got ${r.observed.map(f.int).join(', ')}.</p>`; }
    catch (e) { $('#rOut').innerHTML = errBox(e); }
  }
  groups();

  /* ---------- balance */
  if (d.ready) {
    let con = cs[0].id; onChips('bC', v => con = v);
    $('#bGo').onclick = async () => {
      $('#bGo').disabled = true;
      try {
        const j = await follow(await api('balance', { dataset: d.id, contrast: con }), x => { if (live()) $('#bOut').innerHTML = jobView(x); }); if (!live()) return;
        if (j.state === 'error') throw new Error(j.error); if (j.state === 'cancelled') $('#bOut').innerHTML = msg('warn', 'Cancelled.');
        if (j.state === 'done') balance(j.result);
      } catch (e) { if (live()) $('#bOut').innerHTML = errBox(e); }
      if (live()) $('#bGo').disabled = false;
    };
  }
  function balance(r) {
    const mx = Math.max(r.flag_at * 1.2, ...r.features.map(x => Math.abs(x.smd))), X = v => 150 + v / mx * 144, shown = r.features.slice(0, 20);
    $('#bOut').innerHTML = `${msg(r.ok ? 'ok' : 'bad', r.ok ? 'The groups look alike, as a random split should make them.' : `The groups differ: ${r.n_flagged} feature${r.n_flagged === 1 ? '' : 's'} over the limit, and contact can be predicted with AUC ${r.auc.toFixed(3)}. Lift estimates may be biased.`)}
      <div class="kpis">${kpi('Largest gap', Math.abs(r.features[0].smd).toFixed(3), `in standard deviations. Worry above ${r.flag_at}.`)}${kpi('Can contact be predicted?', r.auc.toFixed(3), 'AUC. 0.5 is a coin flip.')}${kpi('Outside the safe range', f.pct(r.outside), 'share almost sure to be in one group')}</div>
      <div class="bgrid"><div><h3>Gap per feature${r.features.length > 20 ? ' (20 largest)' : ''}</h3><div class="tblwrap"><table class="tbl"><tbody>${shown.map(x => `<tr><td>${esc(x.name)}</td><td class="r num">${x.smd.toFixed(3)}</td><td style="width:50%"><svg class="whisk" viewBox="0 0 300 26" preserveAspectRatio="none" aria-hidden="true">${[-r.flag_at, r.flag_at].map(v => `<line x1="${X(v)}" x2="${X(v)}" y1="2" y2="24" stroke="${C.coral}" stroke-dasharray="3 3"/>`).join('')}<line x1="150" x2="150" y1="2" y2="24" stroke="rgba(14,27,43,.3)"/>${dot(X(x.smd), C.ink)}</svg></td></tr>`).join('')}</tbody></table></div></div>
      <div><h3>Predicted chance of being contacted</h3><p class="cap">The two shapes should overlap.</p><div class="plot" id="bC2"></div></div></div><p class="note">${f.int(r.n)} training customers${r.sampled ? ' (a sample)' : ''}.</p>`;
    paints.b = () => {
      const el = $('#bC2'), e = r.edges, mid = e.slice(1).map((v, i) => (v + e[i]) / 2), fr = frame(el, { h: 250, y: [0, Math.max(...r.hist_treated, ...r.hist_control) * 1.08], x: [e[0], e[e.length - 1]], xt: [0, 10, 20, 30].map(i => [e[i], f.pct(e[i])]), yf: v => f.pct(v, 0), xlabel: 'Predicted chance' });
      const step = h => h.map((v, i) => `${i ? 'L' : 'M'}${fr.X(e[i])},${fr.Y(v)}L${fr.X(e[i + 1])},${fr.Y(v)}`).join('');
      el.innerHTML = `<svg class="chart" viewBox="0 0 ${fr.W} ${fr.H}" role="img" aria-label="Predicted chance of contact for contacted and control customers">${fr.base}<path d="${step(r.hist_treated)}" fill="none" stroke="${C.green}" stroke-width="2.2"/><path d="${step(r.hist_control)}" fill="none" stroke="${C.blue}" stroke-width="2.2" stroke-dasharray="6 3"/></svg><div class="lgd"><span><i style="--c:${C.green}"></i>Contacted</span><span><i class="dash" style="--c:${C.blue}"></i>Control</span></div>`;
      hover(el, fr, mid, i => `<b>${f.pct(e[i])} to ${f.pct(e[i + 1])}</b>` + tipRow('Contacted', f.pct(r.hist_treated[i])) + tipRow('Control', f.pct(r.hist_control[i])));
    }; paints.b();
  }
  await size();
}
DP.screen('experiment', 'Experiments', 'Plan a test, check a split', render, { anyData: true, intro: 'Work out how many customers a test needs, and check that a finished test was split fairly.' });
})();
