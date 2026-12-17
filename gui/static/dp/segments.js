(() => {
const { $, $$, esc, C, f, lift, level, api, qs, msg, errBox, chips, onChips, whisker, loading, kpi } = DP;
const keep = {};
const FLAG = { effect: ['good', 'Clear effect'], chance: ['', 'Could be chance'], none: ['', 'No clear effect'], small: ['', 'Too few results'] };

async function render(box, d, live) {
  const cs = d.contrasts.filter(c => !c.multi), k = keep[d.id] ||= { outcome: d.primary, contrast: cs[0].id, dim: 'all', cross: '', sort: 'listed' };
  let token = 0, data = null;
  box.innerHTML = `<div class="bcard"><div class="form">${d.outcomes.length > 1 ? chips('sO', d.outcomes.map(o => [o.id, o.label]), k.outcome, 'Result') : ''}${cs.length > 1 ? chips('sC', cs.map(c => [c.id, c.label]), k.contrast, 'Comparison') : ''}
    <div class="row2"><div class="fld"><label for="sD">Split customers by</label><select id="sD"><option value="all">Every attribute</option></select></div><div class="fld"><label for="sX">Combine with</label><select id="sX"><option value="">Nothing</option></select></div>
    <div class="fld"><label for="sS">Order</label><select id="sS"><option value="listed">By attribute</option><option value="lift">Largest lift first</option></select></div></div></div></div><div id="sOut" aria-live="polite"></div>`;
  $('#sS').value = k.sort;
  function menus(dims) {
    const o = (sel, first) => first + Object.entries(dims).map(([v, t]) => `<option value="${v}" ${v === sel ? 'selected' : ''}>${esc(t)}</option>`).join('');
    $('#sD').innerHTML = o(k.dim, '<option value="all">Every attribute</option>');
    $('#sX').innerHTML = '<option value="">Nothing</option>' + Object.entries(dims).filter(([v]) => v !== k.dim).map(([v, t]) => `<option value="${v}" ${v === k.cross ? 'selected' : ''}>${esc(t)}</option>`).join('');
    $('#sX').disabled = k.dim === 'all';
  }
  async function load() {
    const my = ++token; if (!data) $('#sOut').innerHTML = loading('Comparing groups'); else $('#sOut').classList.add('busy');
    try { data = await api('segments?' + qs({ dataset: d.id, outcome: k.outcome, contrast: k.contrast, dim: k.dim, cross: k.cross })); if (my !== token || !live()) return; menus(data.dims); paint(); }
    catch (e) { if (my === token && live()) $('#sOut').innerHTML = `<div style="margin-top:14px">${errBox(e)}</div>`; }
    if (my === token && live()) $('#sOut').classList.remove('busy');
  }
  function paint() {
    const r = data, o = r.overall, L = v => lift(v, r.kind, d.currency), rows = k.sort === 'lift' ? [...r.rows].sort((a, b) => b.lift - a.lift) : r.rows;
    const ok = r.rows.filter(x => !x.small && x.lo != null), src = ok.length ? ok : r.rows.filter(x => x.lo != null), hi = Math.max(0, o.hi, ...src.map(x => x.hi)), lo = Math.min(0, o.lo, ...src.map(x => x.lo));
    const differ = r.rows.filter(x => x.differs).length, small = r.rows.filter(x => x.small).length;
    let last = null;
    $('#sOut').innerHTML = `<div class="bgrid"><div class="bcard wide"><h3>${differ ? `${differ} of ${r.comparisons} groups respond differently from everyone else` : 'No group clearly responds differently from everyone else'}</h3>
      <p class="cap">All ${f.int(o.n_treated + o.n_control)} customers in this comparison. Average lift is ${L(o.lift)} (95% range ${L(o.lo)} to ${L(o.hi)}), shown as a dashed line.</p>
      ${msg('warn', `You are looking at ${r.comparisons} groups at once, so some will look special by luck. Labels and adjusted p-values allow for that${small ? `. ${small} ${small === 1 ? 'group has' : 'groups have'} too few results to judge` : ''}.`)}
      <div class="tblwrap"><table class="tbl"><thead><tr><th>Group</th><th class="r">Contacted</th><th class="r">Control</th><th class="r">Lift</th><th style="width:26%">95% range</th><th class="r">Adjusted p</th><th>Finding</th></tr></thead><tbody>${rows.map(x => {
        const h = k.sort === 'listed' && !k.cross && x.dim !== last ? `<tr><td colspan="7" style="padding-top:18px"><b>${esc(r.dims[last = x.dim])}</b></td></tr>` : '', t = FLAG[x.flag];
        return h + `<tr><td>${k.sort === 'lift' && k.dim === 'all' ? `<small>${esc(r.dims[x.dim])}</small>` : ''}${esc(x.label)}</td><td class="r num">${level(x.treated, r.kind, d.currency)}<small>of ${f.int(x.n_treated)}</small></td><td class="r num">${level(x.control, r.kind, d.currency)}<small>of ${f.int(x.n_control)}</small></td><td class="r num">${L(x.lift)}</td>
          <td>${whisker({ v: x.lift, lo: x.lo, hi: x.hi }, lo, hi, x.small ? C.slate : C.ink, o.lift)}<span class="vh">${L(x.lo)} to ${L(x.hi)}</span></td><td class="r num">${f.p(x.p_adj)}</td><td><span class="dtag ${t[0]}" style="margin-left:0">${t[1]}</span>${x.differs ? `<br><span class="dtag best" style="margin:4px 0 0">${x.vs_rest > 0 ? 'Above' : 'Below'} the rest</span>` : ''}</td></tr>`; }).join('')}</tbody></table></div>
      <p class="note"><b>Clear effect</b>: contact changed this group’s result after allowing for ${r.comparisons} looks. <b>Above or below the rest</b>: this group’s lift differs from everyone else’s, which is what justifies treating it differently. <b>Too few results</b>: under 100 customers, or under 10 results, on one side. These are group averages, not effects on one person.</p></div></div>`;
  }
  onChips('sO', v => { k.outcome = v; load(); }); onChips('sC', v => { k.contrast = v; load(); });
  $('#sD').onchange = e => { k.dim = e.target.value; if (k.dim === 'all' || k.dim === k.cross) k.cross = ''; load(); };
  $('#sX').onchange = e => { k.cross = e.target.value; load(); }; $('#sS').onchange = e => { k.sort = e.target.value; if (data) paint(); };
  await load();
}
DP.screen('segments', 'Segments', 'Measured lift by customer group', render, { intro: 'What the experiment measured in each customer group: contacted compared with not contacted. No model is involved.' });
})();
