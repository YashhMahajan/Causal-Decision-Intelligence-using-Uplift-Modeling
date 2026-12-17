/* Shell for the decision screens: routing, dataset choice, API calls, shared charts and helpers. */
window.DP = (() => {
'use strict';
const root = document.getElementById('dp');
const $ = (s, r = root) => r.querySelector(s);
const $$ = (s, r = root) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const C = { green: '#0E9F7E', blue: '#2F7DEB', amber: '#C9830A', ink: '#0E1B2B', slate: '#98A4B4', coral: '#F0603B', muted: '#6C7A8C' };
const SERIES = [C.green, '#7A5AF8', C.amber];

/* ---------- numbers */
const sgn = v => v < 0 ? '−' : '';
const low = s => /^[A-Z]{2}/.test(s) ? s : s.charAt(0).toLowerCase() + s.slice(1);      // keeps SMS as SMS
const an = s => (/^[aeiou]/i.test(s) ? 'an ' : 'a ') + low(s);
/* what a lift changes, in words: "the chance of a purchase" or "spend" */
const goal = o => o.kind === 'amount' ? low(o.label) : 'the chance of ' + an(o.label);
const int = v => Math.round(v).toLocaleString('en-US');
const f = {
  int,
  pct: (v, d = 1) => v == null ? 'n/a' : sgn(v) + Math.abs(v * 100).toFixed(d) + '%',
  per1k: v => v == null ? 'n/a' : sgn(v) + Math.abs(v * 1000).toFixed(2),
  money: (v, cur = '') => { const a = Math.abs(v); return (Math.round(a * 100) ? sgn(v) : '') + cur + a.toLocaleString('en-US', { minimumFractionDigits: a < 100 && Math.abs(a - Math.round(a)) > 0.004 ? 2 : 0, maximumFractionDigits: a < 100 ? 2 : 0 }); },
  p: v => v < 0.001 ? '<0.001' : v.toFixed(3),
  when: s => new Date(s).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }),
};
/* lift of an outcome: percentage points for yes/no results, money for amounts */
const lift = (v, kind, cur = '$', d = 2) => v == null ? 'n/a' : kind === 'amount' ? (v < 0 ? '−' : '+') + cur + Math.abs(v).toFixed(3) : (v < 0 ? '−' : '+') + Math.abs(v * 100).toFixed(d) + ' pts';
const level = (v, kind, cur = '$') => v == null ? 'n/a' : kind === 'amount' ? cur + v.toFixed(2) : f.pct(v, 2);

/* ---------- requests */
class ApiError extends Error { constructor(m, c) { super(m); this.commands = c; } }
async function api(path, body, raw) {
  let r;
  try { r = await fetch('/api/dp/' + path, body === undefined ? undefined : { method: 'POST', body: raw ? body : JSON.stringify(body) }); }
  catch { throw new ApiError('The app is not answering. Check that its window is still open, then try again.'); }
  let j; try { j = await r.json(); } catch { throw new ApiError('The app sent an unreadable answer (' + r.status + ')'); }
  if (!r.ok) throw new ApiError(j.error || r.statusText, j.commands);
  return j;
}
const qs = o => new URLSearchParams(o).toString();
const url = (path, o) => '/api/dp/' + path + '?' + qs(o);

const msg = (kind, html) => `<p class="msg ${kind}"${kind === 'bad' ? ' role="alert"' : ''}>${html}</p>`;
const errBox = e => msg('bad', esc(e.message));
const loading = t => `<p class="loading" role="status">${t}</p>`;
const commands = c => `<pre class="cmd" tabindex="0">${c.map(esc).join('\n')}</pre>`;
const missing = d => `<div class="bcard wide"><h3>${esc(d.title)} has not been prepared on this computer</h3>
  <p class="cap">Missing: ${d.missing.map(esc).join(', ')}. Run these in the project folder, in the same Python environment as this app, then check again.</p>
  ${commands(d.commands)}<div class="btns" style="margin-top:14px"><button class="btn" type="button" data-recheck>Check again</button></div></div>`;
const noModel = d => `<div class="bcard wide"><h3>No model is active for ${esc(d.title)}</h3><p class="cap">Train one first. It takes a few seconds on the smaller datasets.</p>
  <button class="run" type="button" data-go="models">Open Model Lab</button></div>`;
const chips = (id, items, val, label) => `<div class="fld"><span class="flabel" id="${id}L">${label}</span><div class="chips" id="${id}" role="group" aria-labelledby="${id}L">${items.map(([v, t]) => `<button type="button" class="chipbtn" data-v="${esc(v)}" aria-pressed="${v === val}">${esc(t)}</button>`).join('')}</div></div>`;
function onChips(id, fn) {
  const box = $('#' + id); if (!box) return;
  box.addEventListener('click', e => { const b = e.target.closest('[data-v]'); if (!b) return; box.querySelectorAll('[data-v]').forEach(x => x.setAttribute('aria-pressed', x === b)); fn(b.dataset.v); });
}
const VERDICT = { beats: ['good', 'Beats random'], worse: ['bad', 'Worse than random'], unproven: ['', 'Not shown to beat random'] };
const verdictTag = v => `<span class="dtag ${VERDICT[v][0]}" style="margin-left:0">${VERDICT[v][1]}</span>`;

/* ---------- charts. One x axis, one y axis, recessive grid, hover readout on every chart. */
function ticks(lo, hi, n = 4) {
  const raw = (hi - lo) / n || 1, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].find(m => m * p >= raw) * p, out = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + s * 1e-6; v += s) out.push(Math.abs(v) < s * 1e-6 ? 0 : v);
  return out;
}
function frame(el, o) {
  const W = Math.max(300, el.clientWidth || 600), H = o.h || 260, L = o.left || 58, R = 14, T = 12, B = o.xlabel ? 44 : 28;
  let [lo, hi] = o.y; if (lo === hi) { lo -= 1; hi += 1; }
  const X = v => L + (W - L - R) * (v - o.x[0]) / (o.x[1] - o.x[0]), Y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  const g = ticks(lo, hi).map(v => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${v === 0 ? 'rgba(14,27,43,.3)' : 'rgba(14,27,43,.07)'}"/><text x="${L - 8}" y="${Y(v) + 3.5}" font-size="10.5" fill="${C.muted}" text-anchor="end">${esc(o.yf(v))}</text>`).join('');
  const xt = (o.xt || []).map(([v, t]) => `<text x="${X(v)}" y="${T + H - T - B + 17}" font-size="10.5" fill="${C.muted}" text-anchor="middle">${esc(t)}</text>`).join('');
  const xl = o.xlabel ? `<text x="${(L + W - R) / 2}" y="${H - 6}" font-size="10.5" fill="${C.muted}" text-anchor="middle">${esc(o.xlabel)}</text>` : '';
  return { W, H, L, R, T, B, X, Y, base: g + xt + xl };
}
const path = (xs, ys, X, Y) => ys.map((v, i) => (i ? 'L' : 'M') + X(xs[i]).toFixed(1) + ',' + Y(v).toFixed(1)).join('');
function hover(el, fr, xs, html) {
  const svg = el.querySelector('svg'), tip = document.createElement('div'); tip.className = 'tip'; tip.hidden = true; el.appendChild(tip);
  const ln = document.createElementNS('http://www.w3.org/2000/svg', 'line');
  ln.setAttribute('y1', fr.T); ln.setAttribute('y2', fr.H - fr.B); ln.setAttribute('stroke', C.ink); ln.setAttribute('stroke-opacity', '.35'); ln.style.display = 'none'; svg.appendChild(ln);
  svg.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(), mx = (e.clientX - r.left) * fr.W / r.width; let b = 0;
    xs.forEach((x, i) => { if (Math.abs(fr.X(x) - mx) < Math.abs(fr.X(xs[b]) - mx)) b = i; });
    const px = fr.X(xs[b]); ln.style.display = ''; ln.setAttribute('x1', px); ln.setAttribute('x2', px);
    tip.hidden = false; tip.innerHTML = html(b);
    const sx = px * r.width / fr.W; tip.style.left = (sx + tip.offsetWidth + 18 > r.width ? Math.max(0, sx - tip.offsetWidth - 12) : sx + 12) + 'px'; tip.style.top = '8px';
  });
  svg.addEventListener('pointerleave', () => { tip.hidden = true; ln.style.display = 'none'; });
}
const tipRow = (a, b) => `<div class="row"><span>${esc(a)}</span><span>${esc(b)}</span></div>`;

/* lines over 0-100% of customers. series: {name, color, v[101], lo, hi, dash} */
function shareChart(el, o) {
  const xs = Array.from({ length: 101 }, (_, i) => i), all = o.series.flatMap(s => [...s.v, ...(s.lo || []), ...(s.hi || [])]);
  const lo = Math.min(0, ...all), hi = Math.max(0, ...all), pad = (hi - lo) * 0.06;
  const fr = frame(el, { y: [lo - (lo < 0 ? pad : 0), hi + pad], x: [0, 100], xt: [0, 25, 50, 75, 100].map(v => [v, v + '%']), yf: o.yf, xlabel: o.xlabel, left: o.left });
  const { X, Y } = fr, P = v => path(xs, v, X, Y);
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${fr.W} ${fr.H}" role="img" aria-label="${esc(o.label)}">${fr.base}
    ${o.series.filter(s => s.lo).map(s => `<path d="${P(s.hi)}L${[...xs].reverse().map(i => X(i).toFixed(1) + ',' + Y(s.lo[i]).toFixed(1)).join('L')}Z" fill="${s.color}" opacity=".13"/>`).join('')}
    ${o.mark != null ? `<line x1="${X(o.mark)}" x2="${X(o.mark)}" y1="${fr.T}" y2="${fr.H - fr.B}" stroke="${C.ink}" stroke-dasharray="2 3"/><text x="${X(o.mark) + (o.mark > 80 ? -6 : 6)}" y="${fr.T + 9}" font-size="10.5" fill="${C.ink}" text-anchor="${o.mark > 80 ? 'end' : 'start'}">${esc(o.markLabel)}</text>` : ''}
    ${o.series.map(s => `<path d="${P(s.v)}" fill="none" stroke="${s.color}" stroke-width="${s.dash ? 1.6 : 2.2}" ${s.dash ? 'stroke-dasharray="5 4"' : ''} stroke-linejoin="round"/>`).join('')}</svg>
    <div class="lgd">${o.series.map(s => `<span><i class="${s.dash ? 'dash' : ''}" style="--c:${s.color}"></i>${esc(s.name)}${s.lo ? ', with 95% band' : ''}</span>`).join('')}</div>`;
  hover(el, fr, xs, i => `<b>Top ${i}%</b>` + o.series.map(s => tipRow(s.name, o.tf ? o.tf(s.v[i]) : o.yf(s.v[i])) + (s.lo ? tipRow('95% range', `${(o.tf || o.yf)(s.lo[i])} to ${(o.tf || o.yf)(s.hi[i])}`) : '')).join(''));
}
function groupChart(el, rows, o) {
  const v = rows.flatMap(r => [r.lo, r.hi, r.pred, 0]).filter(x => x != null), pad = (Math.max(...v) - Math.min(...v)) * .06;
  const xs = rows.map(r => r.group), fr = frame(el, { y: [Math.min(...v) - pad, Math.max(...v) + pad], x: [.5, rows.length + .5], xt: xs.map(x => [x, String(x)]), yf: o.yf, xlabel: 'Tenths, highest predicted lift first', left: o.left });
  const { X, Y } = fr, bw = Math.min(26, (X(2) - X(1)) * .6);
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${fr.W} ${fr.H}" role="img" aria-label="Measured and predicted lift by tenth of customers">${fr.base}
    ${rows.map(r => r.obs == null ? '' : `<rect x="${X(r.group) - bw / 2}" y="${Math.min(Y(0), Y(r.obs))}" width="${bw}" height="${Math.max(1, Math.abs(Y(r.obs) - Y(0)))}" rx="4" fill="${C.green}" opacity=".85"/><line x1="${X(r.group)}" x2="${X(r.group)}" y1="${Y(r.hi)}" y2="${Y(r.lo)}" stroke="${C.ink}" stroke-width="1.4" opacity=".55"/>`).join('')}
    ${rows.map(r => `<circle cx="${X(r.group)}" cy="${Y(r.pred)}" r="4.5" fill="#fff" stroke="${C.ink}" stroke-width="2"/>`).join('')}</svg>
    <div class="lgd"><span><i class="box" style="--c:${C.green}"></i>Measured, with 95% range</span><span><svg width="12" height="12" style="vertical-align:-1px;margin-right:6px"><circle cx="6" cy="6" r="4" fill="#fff" stroke="${C.ink}" stroke-width="2"/></svg>Predicted</span></div>`;
  hover(el, fr, xs, i => `<b>Tenth ${xs[i]}</b><div class="meta">${int(rows[i].n)} customers</div>` + tipRow('Measured', o.tf(rows[i].obs)) + tipRow('95% range', `${o.tf(rows[i].lo)} to ${o.tf(rows[i].hi)}`) + tipRow('Predicted', o.tf(rows[i].pred)));
}
/* a round dot that stays round when the svg is stretched */
const dot = (x, color) => `<line x1="${x}" x2="${x + .01}" y1="13" y2="13" stroke="${color}" stroke-width="9" stroke-linecap="round"/>`;
/* value with its interval on a shared scale */
function whisker(r, lo, hi, color = C.ink, ref = null) {
  const X = v => 6 + 288 * (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo || 1);
  if (r.lo == null) return '<span class="muted">not enough customers</span>';
  return `<svg class="whisk" viewBox="0 0 300 26" preserveAspectRatio="none" aria-hidden="true"><line x1="${X(0)}" x2="${X(0)}" y1="2" y2="24" stroke="rgba(14,27,43,.35)"/>${ref == null ? '' : `<line x1="${X(ref)}" x2="${X(ref)}" y1="2" y2="24" stroke="${C.slate}" stroke-dasharray="2 3"/>`}<line x1="${X(r.lo)}" x2="${X(r.hi)}" y1="13" y2="13" stroke="${color}" stroke-width="3" stroke-linecap="round" opacity=".4"/>${dot(X(r.v), color)}</svg>`;
}
const kpi = (k, v, note = '', cls = '') => `<div class="kpi ${cls}"><div class="k">${k}</div><div class="v">${v}</div><div class="kn">${note}</div></div>`;

/* ---------- background jobs */
function jobView(j) {
  const done = j.stages.filter(s => s.state === 'done').length, CHECK = '<svg viewBox="0 0 12 12"><path d="M2.5 6.3l2.4 2.4 4.6-5"/></svg>';
  const live = j.state === 'running' || j.state === 'queued';
  const head = j.state === 'queued' ? 'Waiting for another job to finish' : `${done} of ${j.stages.length} steps done`;
  return `<div class="stepsum"><span role="status">${head}</span>${live ? `<button type="button" class="linkbtn" data-cancel="${j.id}" ${j.cancelling ? 'disabled' : ''}>${j.cancelling ? 'Stopping after this step' : 'Cancel'}</button>` : ''}</div>
    <div class="progress"><div style="width:${done / j.stages.length * 100}%"></div></div>
    <ol style="list-style:none;margin:0;padding:0">${j.stages.map(s => `<li class="step ${s.state}"><span class="ico">${CHECK}</span><div><h4>${esc(s.title)}</h4><p>${esc(s.detail || '')}</p></div><span class="ms">${s.ms == null ? '' : s.ms < 1000 ? s.ms + ' ms' : (s.ms / 1000).toFixed(1) + ' s'}</span></li>`).join('')}</ol>`;
}
async function follow(job, paint) {
  let j = job, misses = 0;
  while (true) {
    paint(j);
    if (j.state !== 'queued' && j.state !== 'running') return j;
    await new Promise(r => setTimeout(r, 250));
    try { j = await api('job?' + qs({ id: job.id })); misses = 0; } catch (e) { if (++misses > 8 || /gone/.test(e.message)) throw e; }
  }
}

/* ---------- shell and routing */
const screens = {}, order = [];
const S = { cat: null, ds: 'hillstrom', screen: null, token: 0 };
const ds = () => S.cat.datasets.find(d => d.id === S.ds);
const screen = (id, title, hint, render, opt = {}) => { screens[id] = { title, hint, render, ...opt }; order.push(id); };
async function refresh() { S.cat = await api('catalog'); rail(); }
function rail() {
  $('#dpData').innerHTML = S.cat.datasets.map(d => `<button type="button" role="radio" data-ds="${d.id}" aria-checked="${d.id === S.ds}">${esc(d.title.split(' ')[0])}</button>`).join('');
  $('#dpAbout').textContent = ds().about + (ds().ready ? '' : ' Not prepared on this computer yet.');
  $$('.dp-nav button').forEach(b => b.dataset.go === S.screen ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current'));
  activeCard();
}
async function activeCard() {
  const el = $('#dpActive'), d = ds(), my = d.id;
  if (!d.active) { el.innerHTML = '<b>No active model</b>Scoring and targeting need one.'; return; }
  try {
    const r = await api('run?' + qs({ id: d.active })), c = r.config; if (my !== S.ds) return;
    el.innerHTML = `<b>Active: v${c.version}, ${c.learner}-learner</b>${esc(d.outcomes.find(o => o.id === c.outcome).label)}, ${esc(low(d.contrasts.find(x => x.id === c.contrast).label))}${c.mode === 'quick' ? ', quick mode' : ''}<br>${verdictTag(r.metrics.verdict)}${r.warnings.map(w => msg('warn', esc(w))).join('')}`;
  } catch (e) { el.innerHTML = errBox(e); }
}
function shell() {
  root.innerHTML = `<aside class="rail"><header class="brand">${document.querySelector('body > .rail .brand').innerHTML}</header>
    <nav class="seg modes" aria-label="Workspace"><button type="button" data-explore>Explore</button><button type="button" aria-current="page">Decide</button></nav>
    <div class="label" id="dpDL">Experiment</div><div class="seg" id="dpData" role="radiogroup" aria-labelledby="dpDL"></div><p class="blurb" id="dpAbout"></p>
    <nav class="dp-nav" aria-label="Decision screens">${order.map(id => `<button type="button" data-go="${id}"><b>${screens[id].title}</b><span>${screens[id].hint}</span></button>`).join('')}</nav>
    <div class="dp-active" id="dpActive" aria-live="polite"></div></aside>
    <main class="stage board-on"><section class="board" id="dpBoard"></section></main>`;
}
async function show(id) {
  if (!screens[id]) id = 'models';
  const my = ++S.token, s = screens[id]; S.screen = id;
  root.hidden = false; document.body.classList.add('dp-on');
  if (!root.firstChild) shell();
  const b = $('#dpBoard'); b.scrollTop = 0;
  const head = `<header class="bhead"><h2>${s.title}</h2><p>${s.intro || s.hint}</p></header>`;
  b.innerHTML = head + loading('Loading');
  try {
    await refresh(); if (my !== S.token) return;
    const d = ds(), box = document.createElement('div');
    b.innerHTML = head; b.appendChild(box);
    if (!d.ready && !s.anyData) { box.innerHTML = missing(d); return; }
    if (s.needsModel && !d.active) { box.innerHTML = noModel(d); return; }
    box.innerHTML = loading('Loading');
    await s.render(box, d, () => my === S.token);
  } catch (e) { if (my === S.token) b.innerHTML = head + errBox(e) + (e.commands ? commands(e.commands) : ''); }
}
function route() {
  const m = location.hash.match(/^#decide\/(\w+)(?:\/(\w+))?/);
  if (!m) { S.token++; S.screen = null; root.hidden = true; document.body.classList.remove('dp-on'); return; }
  if (m[2] && (S.cat ? S.cat.datasets.some(d => d.id === m[2]) : /^(hillstrom|x5|lenta)$/.test(m[2]))) S.ds = m[2];
  show(m[1]);
}
const go = (id, d = S.ds) => { const h = `#decide/${id}/${d}`; if (location.hash === h) show(id); else location.hash = h; };
document.addEventListener('click', e => {
  const t = e.target.closest('[data-dp],[data-go],[data-explore],[data-ds],[data-recheck],[data-cancel]'); if (!t) return;
  const x = t.dataset;
  if (x.dp) go(x.dp); else if (x.go) go(x.go); else if ('explore' in x) location.hash = '';
  else if (x.ds) go(S.screen, x.ds); else if ('recheck' in x) show(S.screen);
  else if (x.cancel) { t.disabled = true; api('cancel', { id: x.cancel }).catch(() => {}); }
});
document.addEventListener('keydown', e => {
  const b = e.target.closest?.('#dpData [data-ds]'); if (!b || !/^Arrow(Left|Right)$/.test(e.key)) return;
  const l = S.cat.datasets.map(d => d.id), n = l[(l.indexOf(S.ds) + (e.key === 'ArrowRight' ? 1 : l.length - 1)) % l.length];
  go(S.screen, n); setTimeout(() => $(`#dpData [data-ds="${n}"]`)?.focus(), 300);
});
window.addEventListener('hashchange', route);
let rz = 0, lastW = innerWidth; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (innerWidth !== lastW) { lastW = innerWidth; root.dispatchEvent(new Event('dp-resize')); } }, 150); });
document.addEventListener('DOMContentLoaded', route);
return { low, an, goal, dot, $, $$, esc, C, SERIES, f, lift, level, api, qs, url, msg, errBox, loading, chips, onChips, VERDICT, verdictTag, shareChart, groupChart, frame, path, hover, tipRow, whisker, kpi, jobView, follow, screen, refresh, show, go, root, S };
})();
