(() => {
const { low, an, $, esc, C, f, lift, api, qs, url, msg, errBox, kpi, whisker, loading, shareChart, S } = DP;
const keep = {}; let repaint = () => {};
DP.root.addEventListener('dp-resize', () => S.screen === 'target' && repaint());

async function render(box, d, live) {
  const df = await api('defaults?' + qs({ dataset: d.id })); if (!live()) return;
  const c = df.run, cur = d.currency, out = d.outcomes.find(o => o.id === c.outcome), amount = out.kind === 'amount';
  const k = keep[c.id] ||= { cost: d.default_cost, value: df.value ?? '', budget: Math.round(df.audience * 0.2 * d.default_cost * 100) / 100, audience: 'holdout' };
  if (DP.lastScore && df.scores.some(s => s.id === DP.lastScore)) { k.audience = DP.lastScore; DP.lastScore = null; }
  if (k.audience !== 'holdout' && !df.scores.some(s => s.id === k.audience)) k.audience = 'holdout';
  const unit = cur ? ` (${cur})` : '';
  const num = (id, label, hint) => `<div class="fld"><label for="t_${id}">${label}${unit}</label><input id="t_${id}" type="number" min="0" step="any" inputmode="decimal" value="${k[id]}" required><small><span class="syn">assumption</span> ${hint}</small></div>`;
  box.innerHTML = `<div class="bgrid"><div class="bcard wide"><h3>Campaign</h3><p class="cap">The list takes customers in order of estimated lift, stops when a contact no longer pays for itself, and stays within budget.</p>
    ${df.verdict === 'beats' ? '' : msg('warn', `The active model is ${df.verdict === 'worse' ? 'worse than' : 'not shown to beat'} random targeting, so its picks may be no better than chance.`)}${df.warnings.map(w => msg('warn', esc(w))).join('')}
    <form class="form" id="tF" novalidate><div class="row2"><div class="fld"><label for="t_aud">Customers to choose from</label><select id="t_aud"><option value="holdout">Held-out customers (${f.int(df.audience)})</option>${df.scores.filter(s => s.scored).map(s => `<option value="${s.id}" ${s.id === k.audience ? 'selected' : ''}>${esc(s.file)} (${f.int(s.scored)}, ${f.when(s.created)})</option>`).join('')}</select><small>Files scored with the active model are listed too.</small></div>
      ${num('cost', `Cost per ${esc(d.contact)}`, 'The experiment did not record costs.')}${num('value', amount ? 'Profit per 1 of extra spend' : `Profit per extra ${esc(low(out.label))}`, df.value_note ? esc(df.value_note) : 'This dataset has no money figures, so enter your own.')}${num('budget', 'Budget', 'The most you want to spend on contacts.')}</div>
      <div class="btns"><button class="run" type="submit" id="tGo">Build contact list</button></div></form></div></div><div id="tOut" aria-live="polite"></div>`;

  $('#tF').onsubmit = async e => {
    e.preventDefault(); let bad = null;
    for (const [id, lo, what] of [['cost', 0, 'Contact cost'], ['value', null, 'Profit per result'], ['budget', 0, 'Budget']]) {
      const el = $('#t_' + id), v = parseFloat(el.value), ok = Number.isFinite(v) && (lo === null ? v > 0 : v >= lo);
      el.setAttribute('aria-invalid', !ok); if (!ok && !bad) bad = [el, `${what} must be a number ${lo === null ? 'above 0' : 'of 0 or more'}.`]; k[id] = el.value;
    }
    k.audience = $('#t_aud').value;
    if (bad) { $('#tOut').innerHTML = `<div style="margin-top:14px">${msg('bad', bad[1])}</div>`; bad[0].focus(); return; }
    $('#tGo').disabled = true; $('#tOut').innerHTML = loading('Choosing customers and measuring the result');
    try { const r = await api('optimize', { dataset: d.id, ...k }); if (live()) paint(r); } catch (x) { if (live()) $('#tOut').innerHTML = `<div style="margin-top:14px">${errBox(x)}</div>`; }
    if (live()) $('#tGo').disabled = false;
  };

  function paint({ decision: p, top }) {
    const r = p.result, m = r.measured, v = r.verdict, M = x => f.money(x, cur), R = a => `${M(a[0])} to ${M(a[1])}`, L = x => lift(x, out.kind, cur), held = p.audience_id === 'holdout';
    const files = `<div class="btns" style="margin-top:16px">${r.n ? `<a class="btn" href="${url('targets.csv', { id: p.id })}" download>Download contact list</a>` : ''}<a class="btn" href="${url('report.html', { id: p.id })}" download>Download decision report</a></div>`;
    if (!r.n) { $('#tOut').innerHTML = `<div class="bgrid"><div class="bcard wide"><h3>Contact nobody at these prices</h3><p class="cap">${r.limit === 'budget' ? 'The budget does not cover a single contact.' : 'No customer’s estimated lift is worth the cost of contacting them.'}</p>${files}</div></div>`; repaint = () => {}; return; }
    const stop = { budget: 'The budget ran out first.', profit: 'Everyone left out is estimated to cost more than they bring in.', audience: 'Every customer is estimated to be worth contacting.' }[r.limit];
    const say = !m ? ['warn', 'Too few held-out customers are comparable to this list, so its profit can’t be measured. Only the model’s own estimate is shown.']
      : [v.profit === 'profit' && v.random !== 'worse' && v.random !== 'unproven' ? 'ok' : v.profit === 'loss' || v.random === 'worse' ? 'bad' : 'warn',
        { profit: 'Likely to make money: the whole range is above zero.', loss: 'Likely to lose money: the whole range is below zero.', unclear: 'A loss is possible: the range includes zero.' }[v.profit] + ' ' +
        { beats: 'The model’s picks beat the same number of random customers.', worse: 'The model’s picks did worse than the same number of random customers.', same: 'The list is everyone, so there is no ranking to test.', unproven: 'The model’s picks are not shown to beat the same number of random customers.' }[v.random]];
    const rows = m ? [['This list', r.n, m.profit, m.profit_ci, C.green], ['Same number at random', r.n, m.random_profit, m.random_ci, C.ink], [`Everyone${m.everyone_cost > p.inputs.budget ? ' (over budget)' : ''}`, r.audience, m.everyone_profit, m.everyone_ci, C.ink]] : [];
    const hi = Math.max(0, ...rows.map(x => x[3][1])), lo = Math.min(0, ...rows.map(x => x[3][0]));
    $('#tOut').innerHTML = `<div class="bgrid"><div class="bcard wide"><h3>Contact ${f.int(r.n)} of ${f.int(r.audience)} customers</h3><p class="cap">${stop}</p>${msg(...say)}
        <div class="kpis">${m ? kpi('Expected incremental profit', M(m.profit), `95% range ${R(m.profit_ci)}`) + kpi('Gain over random', M(m.gain_profit), `95% range ${R(m.gain_profit_ci)}`) : ''}${kpi('Model’s own profit estimate', M(r.estimate.profit), 'before checking against the experiment')}${kpi('Campaign cost', M(r.spend), `of a ${M(p.inputs.budget)} budget`)}</div>
        ${m ? `<div class="tblwrap" style="margin-top:18px"><table class="tbl"><thead><tr><th>Plan</th><th class="r">Contacts</th><th class="r">Expected profit</th><th class="r">95% range</th><th style="width:36%"></th></tr></thead><tbody>${rows.map(x => `<tr><td>${x[0]}</td><td class="r num">${f.int(x[1])}</td><td class="r num">${M(x[2])}</td><td class="r num">${R(x[3])}</td><td>${whisker({ v: x[2], lo: x[3][0], hi: x[3][1] }, lo, hi, x[4])}</td></tr>`).join('')}</tbody></table></div>
        <p class="note">Measured by comparing ${f.int(m.n_treated)} contacted with ${f.int(m.n_control)} not-contacted ${held ? 'held-out customers on this list' : 'held-out experiment customers who score at or above this list’s cut-off. It assumes your customers respond like those in the experiment'}. Cost, profit per result and budget are your assumptions.</p>` : ''}${files}</div>
      <div class="bcard wide"><h3>Profit by share contacted</h3><p class="cap">${held ? 'Measured on held-out customers, next to the model’s estimate.' : 'The model’s estimate only. The experiment can’t trace this curve for your own file.'}</p><div class="plot" id="tC"></div></div>
      <div class="bcard wide"><h3>Ranked contact list</h3><p class="cap">First ${top.length} of ${f.int(r.n)}. Lift and profit per customer are estimates, not proven effects.</p><div class="tblwrap" style="max-height:420px;overflow-y:auto" tabindex="0" role="region" aria-label="Ranked contact list"><table class="tbl"><thead><tr><th>Rank</th><th>Customer</th><th>Contact</th><th class="r">Estimated lift</th><th class="r">Expected profit</th></tr></thead><tbody>${top.map(x => `<tr><td class="num">${x.rank}</td><td>${esc(x.customer_id)}</td><td>${esc(x.contact)}</td><td class="r num">${L(x.estimated_lift)}</td><td class="r num">${M(x.expected_profit)}</td></tr>`).join('')}</tbody></table></div></div></div>`;
    repaint = () => shareChart($('#tC'), { label: 'Incremental profit by share of customers contacted', xlabel: 'Share contacted, highest lift first', yf: M, left: 70, mark: r.n / r.audience * 100, markLabel: 'This list',
      series: [...(r.curve.measured ? [{ name: 'Measured', color: C.green, v: r.curve.measured, lo: r.curve.lo, hi: r.curve.hi }] : []), { name: 'Model’s estimate', color: C.ink, dash: true, v: r.curve.estimate }] });
    repaint();
  }
}
DP.screen('target', 'Targeting', 'Turn a budget into a contact list', render, { needsModel: true, intro: 'Enter what a contact costs and what a result is worth. You get a ranked list, its expected profit, and a check against picking people at random.' });
})();
