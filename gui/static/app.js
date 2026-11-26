(() => {
'use strict';
const $ = (s, r = document) => r.querySelector(s);
const SEG = [
  { n: 'Persuadables', c: '#0E9F7E', d: 'Buy because of the email' },
  { n: 'Sure things',  c: '#2F7DEB', d: 'Would buy anyway' },
  { n: 'Lost causes',  c: '#98A4B4', d: 'Will not buy either way' },
  { n: 'Sleeping dogs', c: '#F0603B', d: 'Email lowers their chance' },
];
const GREY = [176, 188, 203];
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const RGB = SEG.map(s => hex(s.c));
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const pp = (v, d = 2, sign = true) => (sign && v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v * 100).toFixed(d);
const usd = v => (v < 0 ? '−$' : '$') + Math.abs(Math.round(v)).toLocaleString();
const pct = v => (v * 100).toFixed(v < 0.1 ? 2 : 1) + '%';
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

async function api(path, body) {
  const r = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}

/* ============================================================== state */
const S = { meta: null, learner: 'T', result: null, k: 40, cost: 0.10, busy: false };

/* ============================================================== stage */
const Field = (() => {
  const cv = $('#field'), ctx = cv.getContext('2d'), stage = $('#stage');
  const N = 2200;
  let W = 0, H = 0, dpr = 1, dots = [], bands = [], hasData = false, bandsA = 0, amp = 3, ampT = 3, last = 0;
  let hover = -1, selected = -1, pts = null, midMedian = 0;
  const rnd = (() => { let s = 12345; return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296; })();

  dots = Array.from({ length: N }, () => ({
    x: 0, y: 0, tx: 0, ty: 0, ph1: rnd() * 6.28, ph2: rnd() * 6.28, fr: 0.5 + rnd() * 0.9,
    mix: 0, mixT: 0, a: 1, aT: 1, start: 0, seg: -1, bought: 0, rank: 0, jx: rnd() - .5, jy: rnd() - .5,
  }));

  function size() {
    const r = stage.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = r.width; H = r.height;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    layout(false);
  }

  function geometry() {
    const small = W < 620;
    const padL = small ? 14 : 34, padR = small ? 14 : 34, top = small ? 56 : 84, bot = small ? 52 : 78, gap = 10;
    const hh = H - top - bot - gap * 2;
    const fr = [0.40, 0.34, 0.26];
    const bw = W - padL - padR;
    let y = top;
    const out = [];
    fr.forEach(f => { out.push({ x: padL, y, w: bw, h: hh * f }); y += hh * f + gap; });
    return out;                      // [persuadables, middle (sure/lost), sleeping dogs]
  }

  function layout(animate) {
    bands = geometry();
    if (!hasData) {
      const m = 30;
      dots.forEach(d => {
        d.tx = m + (W - 2 * m) * (0.5 + 0.5 * Math.sin(d.ph1 * 97.1)) ;
        d.ty = 70 + (H - 150) * (0.5 + 0.5 * Math.cos(d.ph2 * 53.7));
        if (!animate) { d.x = d.tx; d.y = d.ty; }
      });
      return;
    }
    const lz = W < 620 ? 34 : 46, pad = 14;
    const slot = (s) => {              // rectangle a segment's dots may occupy
      if (s === 0) return bands[0];
      if (s === 3) return bands[2];
      const b = bands[1], half = b.w / 2;
      return s === 2 ? { x: b.x, y: b.y, w: half, h: b.h } : { x: b.x + half, y: b.y, w: half, h: b.h };
    };
    [0, 1, 2, 3].forEach(s => {
      const idx = dots.map((d, i) => i).filter(i => dots[i].seg === s);
      const byTau = [...idx].sort((a, b) => pts.tau[b] - pts.tau[a]);
      const byP0 = [...idx].sort((a, b) => pts.p0[a] - pts.p0[b]);
      const xr = new Map(byP0.map((i, r) => [i, (r + .5) / idx.length]));
      const yr = new Map(byTau.map((i, r) => [i, (r + .5) / idx.length]));
      const R = slot(s), ix = R.x + pad, iy = R.y + lz, iw = R.w - 2 * pad, ih = R.h - lz - pad;
      idx.forEach(i => {
        const d = dots[i];
        d.tx = ix + xr.get(i) * iw + d.jx * 7;
        d.ty = iy + yr.get(i) * ih + d.jy * 7;
        d.xr = xr.get(i);
        if (!animate) { d.x = d.tx; d.y = d.ty; }
      });
    });
  }

  function load(result) {
    pts = result.pts; hasData = true;
    const n = pts.tau.length;
    const mid = [];
    for (let i = 0; i < n; i++) if (pts.seg[i] === 1 || pts.seg[i] === 2) mid.push(pts.p0[i]);
    mid.sort((a, b) => a - b); midMedian = mid.length ? mid[mid.length >> 1] : 0;
    const order = [...Array(n).keys()].sort((a, b) => pts.tau[b] - pts.tau[a]);
    order.forEach((i, r) => { dots[i].rank = r / n; });
    for (let i = 0; i < N; i++) {
      const d = dots[i];
      d.alive = i < n;
      if (d.alive) { d.seg = pts.seg[i]; d.bought = pts.y[i]; d.mixT = 1; }
      else { d.aT = 0; }
    }
    layout(true);
    const now = performance.now();
    dots.forEach(d => { d.start = now + (reduceMotion ? 0 : (d.xr || .5) * 650 + rnd() * 220); });
    if (reduceMotion) dots.forEach(d => { d.x = d.tx; d.y = d.ty; d.mix = d.mixT; });
    stage.classList.add('has-data'); $('#legend').hidden = false;
    setPolicy(S.k);
  }

  function setPolicy(k) {
    if (!hasData) return;
    const f = k / 100;
    dots.forEach(d => { if (d.alive) d.aT = d.rank < f ? 1 : 0.16; });
  }
  function agitate(on) { ampT = on ? 11 : (hasData ? 1.1 : 3); }
  const segOf = (tau, p0) => tau > S.result.eps ? 0 : tau < 0 ? 3 : (p0 >= midMedian ? 1 : 2);

  function roundRect(x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  function drawBands() {
    if (bandsA < 0.01 || !S.result) return;
    const segs = S.result.segments, small = W < 620;
    ctx.save(); ctx.globalAlpha = bandsA;
    const draw = (R, s, label = true) => {
      const col = RGB[s];
      roundRect(R.x, R.y, R.w, R.h, 22);
      ctx.fillStyle = `rgba(${col},.075)`; ctx.fill();
      ctx.strokeStyle = `rgba(${col},.30)`; ctx.lineWidth = 1; ctx.stroke();
      if (!label) return;
      ctx.fillStyle = '#0E1B2B'; ctx.font = `700 ${small ? 13 : 16}px "Bricolage Grotesque", system-ui, sans-serif`;
      ctx.fillText(SEG[s].n, R.x + 16, R.y + (small ? 22 : 28));
      const g = segs[s];
      ctx.fillStyle = '#4F5E70'; ctx.font = `400 ${small ? 10 : 11.5}px "JetBrains Mono", ui-monospace, monospace`;
      const txt = g.n ? (small ? `${(g.share * 100).toFixed(0)}% · ${pp(g.pred, 2)} pts` : `${(g.share * 100).toFixed(0)}% of customers · ${pp(g.pred, 2)} pts`) : 'nobody here';
      ctx.fillText(small ? txt : `${SEG[s].d} · ${txt}`, R.x + 16, R.y + (small ? 36 : 46) - (small ? 0 : 0));
    };
    const [bp, bm, bd] = bands, half = bm.w / 2;
    draw(bp, 0);
    draw({ x: bm.x, y: bm.y, w: half - 4, h: bm.h }, 2);
    draw({ x: bm.x + half + 4, y: bm.y, w: half - 4, h: bm.h }, 1);
    draw(bd, 3);
    ctx.restore();
  }

  function frame(ts) {
    const dt = Math.min(0.05, (ts - last) / 1000 || 0.016); last = ts;
    ctx.clearRect(0, 0, W, H);
    bandsA += ((hasData ? 1 : 0) - bandsA) * (1 - Math.exp(-dt * 3.2));
    amp += (ampT - amp) * (1 - Math.exp(-dt * 4));
    drawBands();
    const k = 1 - Math.exp(-dt * (reduceMotion ? 60 : 5.5)), km = 1 - Math.exp(-dt * 4.5), t = ts / 1000;
    const R = 3.1;
    for (let i = 0; i < N; i++) {
      const d = dots[i];
      if (d.alive === false && d.a < 0.01) continue;
      if (ts >= d.start) { d.x += (d.tx - d.x) * k; d.y += (d.ty - d.y) * k; d.mix += (d.mixT - d.mix) * km; }
      d.a += (d.aT - d.a) * (1 - Math.exp(-dt * 7));
      const w = reduceMotion ? 0 : amp;
      const px = d.x + Math.sin(t * d.fr + d.ph1) * w, py = d.y + Math.cos(t * d.fr * .83 + d.ph2) * w;
      d.px = px; d.py = py;
      const c = d.seg >= 0 ? RGB[d.seg] : GREY, m = d.mix;
      ctx.fillStyle = `rgba(${GREY[0] + (c[0] - GREY[0]) * m | 0},${GREY[1] + (c[1] - GREY[1]) * m | 0},${GREY[2] + (c[2] - GREY[2]) * m | 0},${(d.a * (0.55 + 0.4 * m)).toFixed(3)})`;
      ctx.beginPath(); ctx.arc(px, py, R * (i === hover || i === selected ? 1.5 : 1), 0, 6.283); ctx.fill();
      if (d.bought && d.mix > 0.6 && d.a > 0.3) {
        ctx.strokeStyle = `rgba(14,27,43,${(d.a * .85).toFixed(2)})`; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(px, py, R + 2.6, 0, 6.283); ctx.stroke();
      }
    }
    if (selected >= 0) {
      const d = dots[selected];
      ctx.strokeStyle = '#0E1B2B'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(d.px, d.py, 9, 0, 6.283); ctx.stroke();
    }
    requestAnimationFrame(frame);
  }

  function nearest(mx, my) {
    let best = -1, bd = 13 * 13;
    for (let i = 0; i < N; i++) {
      const d = dots[i];
      if (!d.alive || d.a < 0.5) continue;
      const dx = d.px - mx, dy = d.py - my, q = dx * dx + dy * dy;
      if (q < bd) { bd = q; best = i; }
    }
    return best;
  }
  const rel = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  cv.addEventListener('pointermove', e => {
    if (!hasData) return;
    const [x, y] = rel(e); const i = nearest(x, y);
    if (i !== hover) { hover = i; Tip.show(i, x, y); }
    else if (i >= 0) Tip.move(x, y);
    cv.style.cursor = i >= 0 ? 'pointer' : 'default';
  });
  cv.addEventListener('pointerleave', () => { hover = -1; Tip.hide(); });
  cv.addEventListener('click', e => {
    if (!hasData) return;
    const [x, y] = rel(e); const i = nearest(x, y);
    if (i >= 0) { selected = i; Tip.hide(); Inspector.open(i); } else { selected = -1; Inspector.close(); }
  });

  new ResizeObserver(size).observe(stage);
  document.addEventListener('visibilitychange', () => { last = performance.now(); });
  size(); requestAnimationFrame(frame);

  return {
    load, setPolicy, agitate, segOf,
    get pts() { return pts; },
    deselect() { selected = -1; },
    reset() { hasData = false; stage.classList.remove('has-data'); $('#legend').hidden = true; dots.forEach(d => { d.seg = -1; d.mixT = 0; d.aT = 1; d.alive = true; d.bought = 0; }); layout(true); Inspector.close(); },
  };
})();

/* ============================================================== tooltip */
const Tip = (() => {
  const el = $('#tip'), stage = $('#stage');
  function place(x, y) {
    const w = 218, h = el.offsetHeight || 150;
    let left = x + 16, top = y + 14;
    if (left + w > stage.clientWidth - 8) left = x - w - 16;
    if (top + h > stage.clientHeight - 8) top = y - h - 14;
    el.style.left = Math.max(8, left) + 'px'; el.style.top = Math.max(8, top) + 'px';
  }
  return {
    show(i, x, y) {
      if (i < 0) return el.hidden = true;
      const p = Field.pts, seg = SEG[p.seg[i]];
      el.innerHTML = `<b>${seg.n}</b><div class="meta">${esc(p.zip[i])} · ${esc(p.channel[i])} · last bought ${p.recency[i]} mo ago</div>
        <div class="row"><span>Chance to buy, no email</span><span>${pct(p.p0[i])}</span></div>
        <div class="row"><span>Chance to buy, email</span><span>${pct(p.p1[i])}</span></div>
        <div class="row"><span>Lift</span><span style="color:${p.tau[i] >= 0 ? '#08785f' : '#c4411f'}">${pp(p.tau[i], 2)} pts</span></div>
        <div class="hint">Click to try what-ifs</div>`;
      el.hidden = false; place(x, y);
    },
    move: place,
    hide() { el.hidden = true; },
  };
})();

/* ============================================================== inspector */
const Inspector = (() => {
  const el = $('#insp');
  let base = null, cur = null, idx = -1, timer = 0, token = 0;
  const hFromV = v => Math.round(3000 * Math.pow(v / 100, 2.2));
  const vFromH = h => Math.round(100 * Math.pow(Math.min(h, 3000) / 3000, 1 / 2.2));

  function open(i) {
    const p = Field.pts; idx = i;
    base = { recency: p.recency[i], history: p.history[i], newbie: !!p.newbie[i], mens: !!p.mens[i], womens: !!p.womens[i], zip: p.zip[i], channel: p.channel[i] };
    cur = { ...base };
    el.hidden = false;
    el.innerHTML = `
      <button class="chipbtn x" id="ix" aria-label="Close" style="padding:0;width:36px;height:36px">✕</button>
      <h3>Customer #${i + 1}</h3>
      <div class="sub">${esc(base.zip)} · changes here re-run the model for this customer</div>
      <div class="field"><label for="ir">Months since last purchase <output id="ro"></output></label><input id="ir" type="range" min="1" max="12" step="1"></div>
      <div class="field"><label for="ih">Spent in past 12 months <output id="ho"></output></label><input id="ih" type="range" min="0" max="100" step="1"></div>
      <div class="field"><label>Usual channel</label><div class="chips" id="ic">${['Web', 'Phone', 'Multichannel'].map(c => `<button type="button" class="chipbtn" data-c="${c}">${c}</button>`).join('')}</div></div>
      <div class="field"><div class="chips"><button type="button" class="chipbtn" id="inew">New customer</button><button type="button" class="chipbtn" id="ireset" style="margin-left:auto">Reset</button></div></div>
      <div class="outcome" id="iout"></div>`;
    sync(); paint(Field.pts.p0[i], Field.pts.p1[i], Field.pts.tau[i]);
    $('#ix').onclick = close;
    $('#ir').oninput = e => { cur.recency = +e.target.value; sync(); queue(); };
    $('#ih').oninput = e => { cur.history = hFromV(+e.target.value); sync(); queue(); };
    $('#ic').onclick = e => { const b = e.target.closest('[data-c]'); if (b) { cur.channel = b.dataset.c; sync(); queue(); } };
    $('#inew').onclick = () => { cur.newbie = !cur.newbie; sync(); queue(); };
    $('#ireset').onclick = () => { cur = { ...base }; sync(); paint(p.p0[i], p.p1[i], p.tau[i]); };
  }
  function sync() {
    $('#ir').value = cur.recency; $('#ro').textContent = cur.recency + ' mo';
    $('#ih').value = vFromH(cur.history); $('#ho').textContent = usd(cur.history);
    el.querySelectorAll('[data-c]').forEach(b => b.setAttribute('aria-pressed', b.dataset.c === cur.channel));
    $('#inew').setAttribute('aria-pressed', cur.newbie);
  }
  function queue() { clearTimeout(timer); timer = setTimeout(go, 110); }
  async function go() {
    const my = ++token;
    try {
      const r = await api('/api/whatif', { learner: S.learner, features: cur });
      if (my === token) paint(r.p0, r.p1, r.tau);
    } catch (e) { $('#iout').innerHTML = `<p class="note">${esc(e.message)}</p>`; }
  }
  function paint(p0, p1, tau) {
    const seg = Field.segOf(tau, p0), mx = Math.max(p0, p1, 0.02) * 1.15;
    $('#iout').innerHTML = `
      <div class="bar"><span>No email</span><div class="track"><div class="fill" style="width:${p0 / mx * 100}%;background:var(--slate)"></div></div><span>${pct(p0)}</span></div>
      <div class="bar"><span>Email</span><div class="track"><div class="fill" style="width:${p1 / mx * 100}%;background:var(--green)"></div></div><span>${pct(p1)}</span></div>
      <div class="lift"><div><div class="label" style="margin:0">Lift from the email</div><strong style="color:${tau >= 0 ? '#08785f' : '#c4411f'}">${pp(tau, 2)} pts</strong></div>
      <span class="tag" style="--c:${SEG[seg].c}"><i></i>${SEG[seg].n}</span></div>`;
  }
  function close() { el.hidden = true; Field.deselect(); idx = -1; }
  document.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
  return { open, close };
})();

/* ============================================================== results */
const Results = (() => {
  const el = $('#results');
  const scale = r => 10000 / r.n_test;

  function policy(r, k, cost) {
    const s = scale(r), c = r.curves, all = c.conv[100] * s, sAll = c.spend[100] * s;
    const contacts = k * 100;
    const conv = c.conv[k] * s, rand = all * k / 100;
    const rev = c.spend[k] * s, revRand = sAll * k / 100;
    return { contacts, conv, rand, all,
      net: rev - contacts * cost, netRand: revRand - contacts * cost, netAll: sAll - 10000 * cost };
  }

  function curveSvg(r, k) {
    const s = scale(r), v = r.curves.conv.map(x => x * s), W = 364, Hh = 168, L = 38, Rr = 8, T = 10, B = 26;
    const hi = Math.max(...v, 1) * 1.12, lo = Math.min(0, ...v);
    const X = i => L + (W - L - Rr) * i / 100, Y = val => T + (Hh - T - B) * (1 - (val - lo) / (hi - lo));
    const line = v.map((val, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(val).toFixed(1)}`).join('');
    const area = `${line}L${X(100)},${Y(0)}L${X(0)},${Y(0)}Z`;
    const rnd = `M${X(0)},${Y(0)}L${X(100)},${Y(v[100])}`;
    const ticks = [0, 25, 50, 75, 100].map(t => `<text x="${X(t)}" y="${Hh - 6}" font-size="10" fill="#6C7A8C" text-anchor="middle">${t}%</text>`).join('');
    const y1 = Math.round(hi / 20) * 20 || 20;
    return `<svg class="chart" viewBox="0 0 ${W} ${Hh}" role="img" aria-label="Extra purchases against share of customers emailed">
      <line x1="${L}" x2="${W - Rr}" y1="${Y(0)}" y2="${Y(0)}" stroke="rgba(14,27,43,.15)"/>
      <text x="${L - 6}" y="${Y(y1) + 3}" font-size="10" fill="#6C7A8C" text-anchor="end">${y1}</text>
      <text x="${L - 6}" y="${Y(0) + 3}" font-size="10" fill="#6C7A8C" text-anchor="end">0</text>
      <path d="${area}" fill="rgba(14,159,126,.10)"/>
      <path d="${rnd}" stroke="#98A4B4" stroke-width="1.5" stroke-dasharray="4 4" fill="none"/>
      <path d="${line}" stroke="#0E9F7E" stroke-width="2.4" fill="none" stroke-linejoin="round"/>
      <line x1="${X(k)}" x2="${X(k)}" y1="${T}" y2="${Hh - B}" stroke="#0E1B2B" stroke-width="1" stroke-dasharray="2 3"/>
      <circle cx="${X(k)}" cy="${Y(v[k])}" r="5.5" fill="#fff" stroke="#0E1B2B" stroke-width="2"/>
      ${ticks}
      <text x="${L + 4}" y="${T + 8}" font-size="10" fill="#08785f">model-picked</text>
      <text x="${W - Rr - 2}" y="${Y(v[100]) + 16}" font-size="10" fill="#6C7A8C" text-anchor="end">random</text></svg>`;
  }

  function whisker(g, scalePp = 0.025) {
    const Wd = 340, mid = Wd / 2, X = v => Math.max(4, Math.min(Wd - 4, mid + v / scalePp * (mid - 6)));
    const ax = `<line x1="4" x2="${Wd - 4}" y1="11" y2="11" stroke="rgba(14,27,43,.12)"/><line x1="${mid}" x2="${mid}" y1="3" y2="19" stroke="rgba(14,27,43,.35)"/>`;
    if (g.obs == null) return `<svg class="chart" viewBox="0 0 ${Wd} 22">${ax}</svg>`;
    return `<svg class="chart" viewBox="0 0 ${Wd} 22">${ax}
      <line x1="${X(g.lo)}" x2="${X(g.hi)}" y1="11" y2="11" stroke="#0E1B2B" stroke-width="3" stroke-linecap="round" opacity=".35"/>
      <circle cx="${X(g.obs)}" cy="11" r="4.5" fill="#0E1B2B"/>
      <path d="M${X(g.pred)},4 l5,7 l-5,7 l-5,-7z" fill="#fff" stroke="${SEG[g.i].c}" stroke-width="2"/></svg>`;
  }

  function decileSvg(rows) {
    const Wd = 340, Hh = 150, T = 8, B = 22, ext = 0.035, mid = T + (Hh - T - B) / 2, half = (Hh - T - B) / 2;
    const Y = v => mid - Math.max(-ext, Math.min(ext, v)) / ext * half, bw = (Wd - 20) / rows.length;
    const bars = rows.map((d, i) => {
      const x = 10 + i * bw + 4, w = bw - 8, y0 = Y(0), y1 = Y(d.obs), cx = x + w / 2;
      const e = d.se * 1.96;
      return `<rect x="${x}" y="${Math.min(y0, y1)}" width="${w}" height="${Math.max(1, Math.abs(y1 - y0))}" rx="3" fill="${d.obs >= 0 ? '#0E9F7E' : '#F0603B'}" opacity=".85"/>
        <line x1="${cx}" x2="${cx}" y1="${Y(d.obs + e)}" y2="${Y(d.obs - e)}" stroke="#0E1B2B" stroke-width="1.2" opacity=".5"/>
        <text x="${cx}" y="${Hh - 6}" font-size="10" fill="#6C7A8C" text-anchor="middle">${d.decile}</text>`;
    }).join('');
    const pred = rows.map((d, i) => `${i ? 'L' : 'M'}${10 + i * bw + bw / 2},${Y(d.pred)}`).join('');
    return `<svg class="chart" viewBox="0 0 ${Wd} ${Hh}" role="img" aria-label="Measured lift by predicted-lift group">
      <line x1="6" x2="${Wd - 6}" y1="${mid}" y2="${mid}" stroke="rgba(14,27,43,.25)"/>${bars}
      <path d="${pred}" fill="none" stroke="#0E1B2B" stroke-width="1.6" stroke-dasharray="3 3"/></svg>`;
  }

  function render(r) {
    const nv = r.naive, gate = r.gate_ok, q = r.qini, proven = q.lo > 0;
    const verdict = proven ? ['Better than random', 'ok', 'Proven on held-out customers']
      : q.p_positive >= 0.9 ? ['Likely better', 'warn', 'Not yet proven']
      : ['Not proven', 'warn', 'Too noisy to call'];
    const best = r.curves.conv.indexOf(Math.max(...r.curves.conv));
    const segs = r.segments.map((g, i) => ({ ...g, i }));
    el.hidden = false;
    el.innerHTML = `
    <div class="card" style="--i:0"><h3>Does it match the experiment?</h3><p class="cap">Two checks before trusting any number.</p>
      <div class="tiles">
        <div class="tile"><div class="k">Average lift per email</div><div class="v">${pp(r.model_ate)} pts</div>
          <div class="s">Experiment measured ${pp(nv.ate)} (${pp(nv.lo)} to ${pp(nv.hi)})</div>
          <span class="badge ${gate ? 'ok' : 'warn'}">${gate ? '✓ Matches the experiment' : '! Differs from the experiment'}</span></div>
        <div class="tile"><div class="k">Picking the right people</div><div class="v" style="font-size:22px;padding-top:4px">${verdict[0]}</div>
          <div class="s">Confidence ${(q.p_positive * 100).toFixed(0)}%. Gain over random: ${(q.coef * 1000).toFixed(2)} extra purchases per 1,000 customers (${(q.lo * 1000).toFixed(2)} to ${(q.hi * 1000).toFixed(2)})</div>
          <span class="badge ${verdict[1]}">${proven ? '✓' : '!'} ${verdict[2]}</span></div>
      </div></div>

    <div class="card" style="--i:1"><h3>See what changed</h3><p class="cap">Before-and-after dashboards for the plan you pick below.</p>
      <div class="jumps"><button class="jumpbtn" data-v="cust" type="button"><b>Customer impact</b><span>Inbox load, purchases, visits, unsubscribes, who gets emailed</span></button>
      <button class="jumpbtn" data-v="ops" type="button"><b>Operations &amp; decisions</b><span>Spend, profit, ROI, send or skip for each group, plan comparison</span></button></div></div>

    <div class="card" style="--i:2"><h3>Who should get the email?</h3><p class="cap">Drag to change how many customers you email. The map updates.</p>
      <div class="slider-row"><strong id="kv"></strong><span id="kt"></span></div>
      <input id="ks" type="range" min="5" max="100" step="1" value="${S.k}" aria-label="Share of customers to email">
      <div id="curve">${curveSvg(r, S.k)}</div>
      <div class="cmp" id="cmp"></div>
      <div class="money" id="money"></div>
      <div class="costrow"><span>Assumed cost per email</span><span class="costin">$<input id="cin" type="number" min="0" step="0.01" value="${S.cost}" aria-label="Cost per email in dollars"></span></div>
      <p id="verdict" class="verdictline"></p>
      <p class="note">Per 10,000 customers. <button class="linkbtn" id="best" type="button">Jump to best cut-off on this data (${best}%)</button> It is picked using noisy data, so don't read it as exact.</p>
    </div>

    <div class="card" style="--i:3"><h3>Four kinds of customer</h3><p class="cap">Diamond is what the model predicted. Dot and bar are what actually happened to held-out customers.</p>
      ${segs.map(g => `<div style="margin-bottom:14px"><span class="tag" style="--c:${SEG[g.i].c};white-space:nowrap"><i></i>${SEG[g.i].n} · ${g.n ? (g.share * 100).toFixed(0) + '%' : '0%'}</span>
        <div style="font:400 12px var(--font-mono);color:var(--ink-2);margin:6px 0 2px">${g.obs == null ? 'no one here' : `predicted ${pp(g.pred)} · measured ${pp(g.obs)} (${pp(g.lo, 1)} to ${pp(g.hi, 1)}) pts`}</div>${whisker(g)}</div>`).join('')}
      <p class="note">Axis runs −2.5 to +2.5 points. Wide bars mean too few buyers to be sure. That is the honest limit of this data.</p></div>

    <div class="card" style="--i:4"><h3>Do the top-ranked respond more?</h3><p class="cap">Customers split into 10 equal groups, most promising first. Bars are measured lift; dashed line is predicted.</p>
      ${decileSvg(r.deciles)}
      <p class="note">A good ranking slopes down from left to right. Only about 1 in 110 customers buys, so each bar is noisy.</p></div>`;
    const ks = $('#ks'), upd = () => {
      const k = +ks.value; S.k = k;
      const p = policy(r, k, S.cost), mx = Math.max(p.conv, p.rand, p.all, 1);
      ks.style.setProperty('--p', ((k - 5) / 95 * 100) + '%');
      $('#kv').textContent = k + '%';
      $('#kt').textContent = `${p.contacts.toLocaleString()} emails per 10,000`;
      $('#curve').innerHTML = curveSvg(r, k);
      $('#cmp').innerHTML = [['Model-picked', p.conv, '#0E9F7E'], ['Random picks', p.rand, '#98A4B4'], ['Email everyone', p.all, '#2F7DEB']]
        .map(([n, v, c]) => `<div class="r"><b>${n}</b><div class="track"><div class="fill" style="--c:${c};width:${Math.max(0, v) / mx * 100}%"></div></div><span class="n">${v.toFixed(0)}</span></div>`).join('')
        + `<div class="note" style="margin:2px 0 0">Extra purchases caused by the email</div>`;
      const better = p.net >= p.netAll;
      $('#money').innerHTML = `<div class="big"><small>Net gain, model-picked</small>${usd(p.net)}</div>
        <div class="side">Random, same size: <b>${usd(p.netRand)}</b><br>Email everyone: <b>${usd(p.netAll)}</b></div>`;
      $('#verdict').className = 'verdictline' + (better ? ' good' : '');
      $('#verdict').textContent = better
        ? `At $${S.cost.toFixed(2)} per email, this selection beats emailing everyone.`
        : `At $${S.cost.toFixed(2)} per email, emailing everyone earns more. Targeting wins when a budget caps the send or each contact costs more.`;
      $('#cin').onchange = e => { S.cost = Math.max(0, +e.target.value || 0); upd(); };
      if (document.activeElement !== $('#cin')) $('#cin').value = S.cost;
      Field.setPolicy(k);
      Boards.update();
    };
    ks.addEventListener('input', upd); upd();
    $('#best').onclick = () => { ks.value = Math.max(5, best); upd(); };
    el.querySelectorAll('.jumpbtn').forEach(b => b.onclick = () => Boards.show(b.dataset.v));
    refresh = upd;
  }
  let refresh = () => {};
  return {
    render, hide() { el.hidden = true; el.innerHTML = ''; refresh = () => {}; },
    refresh: () => refresh(),
    setK(k) { const ks = $('#ks'); if (!ks) return; ks.value = k; refresh(); },
  };
})();

/* ============================================================== business model
   Turns the engine's per-plan running totals into customer and company metrics.
   Counts come from the causal model's per-customer estimates on held-out customers, scaled to
   the company's list size. Anything the experiment can't measure (margin, unsubscribes,
   complaints, industry benchmarks) is an explicit, editable synthetic assumption. */
const SYN = { base: 64000, margin: 0.40, unsub: 0.0020, dogMult: 3, complaint: 0.0003, clv: 12 };
const BENCH = { rate: 0.010, unsub: 0.0020, complaint: 0.0003, cpa: 25, rpe: 0.10, relevance: 0.30 };  // synthetic industry figures
const PLAN = {
  everyone: { n: 'Email everyone', d: 'Status quo: the whole list gets the campaign', c: '#2F7DEB' },
  random:   { n: 'Random picks', d: 'Same number of emails, picked at random', c: '#98A4B4' },
  rfm:      { n: 'RFM rule', d: 'Same number, most recent and highest spenders first', c: '#C9830A' },
  response: { n: 'Purchase-likelihood model', d: 'Same number, most likely to buy first (classic predictive targeting)', c: '#7A5AF8' },
  uplift:   { n: 'Causal plan', d: 'Same number, customers the email changes most first', c: '#0E9F7E' },
};
S.A = { ...SYN }; S.basePlan = 'everyone'; S.view = 'map'; S.rollC = 'extra'; S.rollO = 'net';

const Biz = (() => {
  function raw(r, plan, k) {
    const cum = r.biz.cum;
    if (plan === 'everyone') { plan = 'uplift'; k = 100; }
    if (plan === 'random') {
      const c = cum.uplift, f = k / 100, at = a => a[100] * f;
      return { n: at(c.n), tau: at(c.tau), p1: at(c.p1), tauv: at(c.tauv), harm: at(c.harm), seg: c.seg.map(at), mconv: at(c.mconv), mspend: at(c.mspend) };
    }
    const c = cum[plan], at = a => a[k];
    return { n: at(c.n), tau: at(c.tau), p1: at(c.p1), tauv: at(c.tauv), harm: at(c.harm), seg: c.seg.map(at), mconv: at(c.mconv), mspend: at(c.mspend) };
  }
  function m(r, plan, k) {
    const A = S.A, b = r.biz, x = raw(r, plan, k), s = A.base / r.n_test, all = r.biz.cum.uplift;
    const emailed = x.n * s, pers = x.seg[0] * s, dogs = x.seg[3] * s, extra = x.tau * s;
    const unsubs = (emailed - dogs) * A.unsub + dogs * A.unsub * A.dogMult;
    const complaints = (emailed - dogs) * A.complaint + dogs * A.complaint * A.dogMult;
    const cost = emailed * S.cost, revenue = extra * b.aov, gross = revenue * A.margin, unsubLoss = unsubs * A.clv;
    const net = gross - cost - unsubLoss;
    return {
      plan, k, emailed, alone: A.base - emailed, extra, visits: x.tauv * s,
      buyers: (b.p0_sum + x.tau) * s, visitors: (b.visit_base * r.n_test + x.tauv) * s,
      rate: x.n ? x.p1 / x.n : 0, pers, dogs, wasted: emailed - pers, relevance: emailed ? pers / emailed : 0,
      lost: -x.harm * s, unsubs, complaints, unsubRate: emailed ? unsubs / emailed : 0,
      complaintRate: emailed ? complaints / emailed : 0, kept: A.base - unsubs,
      cost, revenue, gross, unsubLoss, net, roi: cost ? net / cost : 0, cpa: extra > 0 ? cost / extra : null,
      rpe: emailed ? revenue / emailed : 0, wastedSpend: (emailed - pers) * S.cost,
      share: all.tau[100] ? x.tau / all.tau[100] : 0, segEmailed: x.seg.map(v => v * s),
      segAll: all.seg.map(a => a[100] * s), mExtra: x.mconv * s, mRevenue: x.mspend * s,
    };
  }
  function optimal(r, plan = 'uplift') {
    let best = 5, bv = -Infinity;
    for (let k = 5; k <= 100; k++) { const v = m(r, plan, k).net; if (v > bv + 1e-9) { bv = v; best = k; } }
    return best;
  }
  return { m, optimal };
})();

/* ============================================================== dashboards */
const Boards = (() => {
  const el = $('#board');
  const num = v => Math.round(v).toLocaleString();
  const usd2 = v => (v < 0 ? '−$' : '$') + Math.abs(v).toFixed(2);
  const usdK = v => Math.abs(v) >= 100000 ? (v < 0 ? '−$' : '$') + (Math.abs(v) / 1000).toFixed(0) + 'k' : usd(v);
  const pc = (v, d = 1) => (v * 100).toFixed(d) + '%';
  const xx = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2) + '×';
  const NOISE = (() => { let s = 99; const r = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296; return Array.from({ length: 12 }, () => r() + r() + r() - 1.5); })();

  /* change between a before and an after value: direction, whether that is good, and words for it */
  function chg(b, a, up, fmt) {
    const d = a - b, rel = Math.abs(b) > 1e-9 ? d / Math.abs(b) : null;
    const flat = Math.abs(d) < 1e-9 || (rel != null && Math.abs(rel) < 0.0005);
    const good = flat || up == null ? 'neutral' : (d > 0) === up ? 'good' : 'bad';
    const relTxt = rel == null || flat ? '' : ` · ${Math.abs(rel * 100) < 10 ? Math.abs(rel * 100).toFixed(1) : Math.abs(rel * 100).toFixed(0)}%`;
    return { d, flat, good, html: `<span class="delta ${good}"><span class="ar" aria-hidden="true">${flat ? '→' : d > 0 ? '▲' : '▼'}</span>${flat ? 'no change' : (d > 0 ? '+' : '−') + fmt(Math.abs(d)) + relTxt}</span>` };
  }
  const syn = '<span class="syn" title="Synthetic: an assumed figure, not measured in the experiment">synthetic</span>';

  function kpi(o) {
    const c = chg(o.b, o.a, o.up, o.dfmt || o.fmt);
    return `<div class="kpi ${c.good}"><div class="k">${o.label}${o.synth ? syn : ''}</div>
      <div class="v">${o.fmt(o.a)}</div>
      <div class="was">before ${o.fmt(o.b)}</div>${c.html}
      ${o.bench != null ? `<div class="bench">Industry benchmark ${o.fmt(o.bench)} <span class="syn">synthetic</span></div>` : ''}
      ${o.note ? `<div class="kn">${o.note}</div>` : ''}</div>`;
  }

  /* "what changed" feed: each item says whether something was added, removed, increased, reduced or kept */
  function changes(items) {
    return `<ul class="changes">${items.filter(Boolean).map(it => {
      let tag = it.tag, good = it.good;
      if (!tag) {
        const c = chg(it.b, it.a, it.up, it.fmt);
        if (c.flat) { tag = 'Unchanged'; good = 'neutral'; }
        else { tag = c.d > 0 ? (it.upWord || 'Increased') : (it.downWord || 'Reduced'); good = c.good; }
        it.detail = `${it.fmt(it.b)} → ${it.fmt(it.a)} ${c.html}`;
      }
      return `<li><span class="ctag ${good}">${tag}</span><div><b>${it.label}</b><span>${it.detail || ''}</span></div></li>`;
    }).join('')}</ul>`;
  }

  /* ---------------------------------------------------------------- charts */
  const slotW = name => { const x = el.querySelector(`[data-slot="${name}"]`); return Math.max(300, (x && x.clientWidth) || 640); };
  function rollSvg(b, a, fmt, label) {
    const W = slotW('roll'), H = 210, L = 62, R = 12, T = 22, B = 26;
    const vals = NOISE.map((z, i) => (i < 6 ? b : a) * (1 + 0.07 * z));
    const hi = Math.max(0, ...vals) * 1.12 || 1, lo = Math.min(0, ...vals) * 1.12, span = hi - lo || 1;
    const Y = v => T + (H - T - B) * (1 - (v - lo) / span), bw = (W - L - R) / 12;
    const bars = vals.map((v, i) => {
      const x = L + i * bw + 7, y0 = Y(0), y1 = Y(v);
      return `<rect x="${x}" y="${Math.min(y0, y1)}" width="${bw - 14}" height="${Math.max(1, Math.abs(y1 - y0))}" rx="4" fill="${i < 6 ? '#B8C2CF' : '#0E9F7E'}"><title>Week ${i + 1}: ${fmt(v)}</title></rect>
        <text x="${x + (bw - 14) / 2}" y="${H - 8}" font-size="10" fill="#6C7A8C" text-anchor="middle">W${i + 1}</text>`;
    }).join('');
    const avg = (v, i0, c) => `<line x1="${L + i0 * bw + 2}" x2="${L + (i0 + 6) * bw - 2}" y1="${Y(v)}" y2="${Y(v)}" stroke="${c}" stroke-width="1.5" stroke-dasharray="4 3"/>
      <text x="${L + i0 * bw + 4}" y="${Y(v) - 5}" font-size="10.5" fill="${c}">avg ${fmt(v)}</text>`;
    const xs = L + 6 * bw;
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}: six weeks before and six weeks after switching to causal targeting">
      <line x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}" stroke="rgba(14,27,43,.2)"/>
      <text x="${L - 8}" y="${Y(0) + 3}" font-size="10" fill="#6C7A8C" text-anchor="end">0</text>
      <text x="${L - 8}" y="${Y(hi / 1.12) + 3}" font-size="10" fill="#6C7A8C" text-anchor="end">${fmt(hi / 1.12)}</text>
      ${bars}${avg(b, 0, '#4F5E70')}${avg(a, 6, '#08785f')}
      <line x1="${xs}" x2="${xs}" y1="4" y2="${H - B}" stroke="#0E1B2B" stroke-dasharray="2 3"/>
      <text x="${xs + 6}" y="12" font-size="10.5" fill="#0E1B2B">Causal targeting switched on</text></svg>`;
  }

  function profitSvg(r) {
    const W = slotW('profit'), H = 270, L = 66, R = 14, T = 14, B = 28, keys = ['uplift', 'response', 'rfm', 'random'];
    const ser = keys.map(p => ({ p, v: Array.from({ length: 101 }, (_, k) => Biz.m(r, p, k).net) }));
    const all = ser.flatMap(s => s.v), hi = Math.max(0, ...all), lo = Math.min(0, ...all), pad = (hi - lo) * 0.1 || 1;
    const X = k => L + (W - L - R) * k / 100, Y = v => T + (H - T - B) * (1 - (v - lo + pad) / (hi - lo + 2 * pad));
    const path = v => v.map((y, k) => `${k ? 'L' : 'M'}${X(k).toFixed(1)},${Y(y).toFixed(1)}`).join('');
    const opt = Biz.optimal(r), u = ser[0].v;
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Projected net profit against share of customers emailed, for each plan">
      <line x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}" stroke="rgba(14,27,43,.2)"/>
      ${[hi, 0, lo].filter((v, i, a) => a.indexOf(v) === i).map(v => `<text x="${L - 8}" y="${Y(v) + 3}" font-size="10" fill="#6C7A8C" text-anchor="end">${usdK(v)}</text>`).join('')}
      ${[0, 25, 50, 75, 100].map(t => `<text x="${X(t)}" y="${H - 8}" font-size="10" fill="#6C7A8C" text-anchor="middle">${t}%</text>`).join('')}
      ${ser.slice().reverse().map(s => `<path d="${path(s.v)}" fill="none" stroke="${PLAN[s.p].c}" stroke-width="${s.p === 'uplift' ? 2.6 : 1.6}" ${s.p === 'random' ? 'stroke-dasharray="4 4"' : ''} stroke-linejoin="round"/>`).join('')}
      <line x1="${X(S.k)}" x2="${X(S.k)}" y1="${T}" y2="${H - B}" stroke="#0E1B2B" stroke-dasharray="2 3"/>
      <circle cx="${X(S.k)}" cy="${Y(u[S.k])}" r="5.5" fill="#fff" stroke="#0E1B2B" stroke-width="2"/>
      <path d="M${X(opt)},${Y(u[opt]) - 9} l3,6 l6,1 l-4.5,4 l1,6 l-5.5,-3 l-5.5,3 l1,-6 l-4.5,-4 l6,-1z" fill="#0E9F7E" stroke="#fff" stroke-width="1"/>
      <circle cx="${X(100)}" cy="${Y(u[100])}" r="4.5" fill="${PLAN.everyone.c}"/></svg>
      <div class="lgd">${keys.map(p => `<span><i style="--c:${PLAN[p].c}"></i>${PLAN[p].n}</span>`).join('')}<span><i style="--c:${PLAN.everyone.c}"></i>Email everyone (right end)</span><span>★ most profitable cut-off (${opt}%)</span></div>`;
  }

  /* ---------------------------------------------------------------- customer profile (from the 2,200 sampled dots) */
  function profile(r, plan, k) {
    const p = r.pts, n = p.tau.length;
    let idx = [...Array(n).keys()];
    if (plan !== 'everyone' && plan !== 'random') {
      const sc = plan === 'uplift' ? p.tau : plan === 'response' ? p.p1 : p.rfm;
      idx = idx.sort((a, b) => sc[b] - sc[a]).slice(0, Math.max(1, Math.round(n * k / 100)));
    }
    const mean = f => idx.reduce((s, i) => s + f(i), 0) / idx.length;
    const hs = idx.map(i => p.history[i]).sort((a, b) => a - b);
    return {
      tau: mean(i => p.tau[i]), p1: mean(i => p.p1[i]), tauv: mean(i => p.tauv[i]), newbie: mean(i => p.newbie[i]),
      recency: mean(i => p.recency[i]), history: hs[hs.length >> 1],
      web: mean(i => p.channel[i] === 'Web'), phone: mean(i => p.channel[i] === 'Phone'), multi: mean(i => p.channel[i] === 'Multichannel'),
      urban: mean(i => p.zip[i] === 'Urban'), sub: mean(i => p.zip[i] === 'Suburban'), rural: mean(i => p.zip[i] === 'Rural'),
      both: mean(i => p.mens[i] && p.womens[i]),
    };
  }

  /* ---------------------------------------------------------------- shared policy bar */
  function pbar(tab) {
    return `<div class="pbar">
      <div class="pb-l"><div class="label">Before · compare against</div>
        <div class="chips" id="pbBase">${['everyone', 'random', 'rfm', 'response'].map(p => `<button type="button" class="chipbtn" data-p="${p}" aria-pressed="${S.basePlan === p}">${PLAN[p].n}</button>`).join('')}</div>
        <p class="pb-d" data-slot="based"></p></div>
      <div class="pb-r"><div class="label">After · causal plan emails the top</div>
        <div class="pb-k"><strong data-slot="k"></strong><input id="pbS" type="range" min="5" max="100" step="1" aria-label="Share of customers the causal plan emails"></div>
        <p class="pb-d" data-slot="kd"></p></div>
    </div>`;
  }
  const head = (t, s) => `<header class="bhead"><h2>${t}</h2><p>${s}</p></header>`;
  const card = (cls, h, cap, slot, extra = '') => `<div class="bcard ${cls}"><h3>${h}</h3>${cap ? `<p class="cap">${cap}</p>` : ''}${extra}<div data-slot="${slot}"></div></div>`;

  function skeleton(view) {
    if (view === 'cust') return head('Customer impact', 'What customers experience when the company switches from the plan on the left to causal targeting. Every number shows before, after and the change.') + pbar() + `
      <div class="bgrid">
        ${card('wide', 'What changed for customers', null, 'changes')}
        ${card('wide', 'Customer metrics', 'Per campaign, across the whole customer list.', 'kpis')}
        ${card('', 'Customer journey', 'From the list to a purchase. Bars compare before and after inside each step.', 'funnel')}
        ${card('', 'The four groups: who gets emailed now', 'Persuadables are emailed first; Sleeping dogs are left alone.', 'segs')}
        ${card('wide', 'Who receives the email', 'Profile of the emailed customers, before and after. From the 2,200 customers on the map.', 'profile')}
        ${card('wide', 'Simulated rollout: 6 weeks before, 6 weeks after', 'One campaign a week. Weekly noise is synthetic; the averages are the projections above.', 'roll',
          `<div class="chips" id="rollC">${[['extra', 'Extra purchases'], ['emailed', 'Emails received'], ['unsubs', 'Unsubscribes'], ['visits', 'Extra visits']].map(([v, n]) => `<button type="button" class="chipbtn" data-m="${v}">${n}</button>`).join('')}</div>`)}
      </div>`;
    return head('Operations &amp; decisions', 'What the company decides and what it costs or earns. The causal model chooses who to email; this panel prices the choice against the alternatives.') + pbar() + `
      <div class="bgrid">
        ${card('wide decision', 'Decision', null, 'decision', `
          <div class="dctl">
            <button type="button" class="chipbtn" id="optBtn">Use the most profitable cut-off</button>
            <span class="budget"><label for="bud">Campaign budget</label><span class="costin">$<input id="bud" type="number" min="0" step="100"></span><button type="button" class="chipbtn" id="budBtn">Fit plan to budget</button></span>
          </div>`)}
        ${card('wide', 'What changed for the company', null, 'changes')}
        ${card('wide', 'Operating metrics', 'Per campaign. Profit uses the margin and list-health assumptions below.', 'kpis')}
        ${card('wide', 'Profit at every cut-off', 'Projected net profit if each plan emails the top share of customers. Projections use the causal model\'s estimates; the table checks them against the experiment.', 'profit')}
        ${card('wide', 'Plans side by side, at the same send volume', null, 'plans')}
        ${card('', 'Assumptions', 'The experiment measures purchases and spend. The rest is assumed. Change any value and every panel updates.', 'assume', assumeForm())}
        ${card('', 'Simulated rollout: 6 weeks before, 6 weeks after', 'One campaign a week. Weekly noise is synthetic; the averages are the projections.', 'roll',
          `<div class="chips" id="rollO">${[['net', 'Net profit'], ['cost', 'Campaign spend'], ['revenue', 'Extra revenue'], ['roi', 'ROI']].map(([v, n]) => `<button type="button" class="chipbtn" data-m="${v}">${n}</button>`).join('')}</div>`)}
      </div>`;
  }

  const FIELDS = [
    ['base', 'Customers on the list', 1, 1000, ''],
    ['margin', 'Gross margin on extra revenue', 100, 1, '%'],
    ['unsub', 'Unsubscribes per email', 100, 0.01, '%'],
    ['dogMult', 'Sleeping dogs unsubscribe this many times as often', 1, 0.5, '×'],
    ['clv', 'Future profit lost per unsubscribe', 1, 1, '$'],
    ['complaint', 'Spam complaints per email', 100, 0.01, '%'],
  ];
  function assumeForm() {
    return `<div class="assume">${FIELDS.map(([k, l, mul, st, u]) => `<label><span>${l}${k === 'base' ? '' : syn}</span>
      <span class="costin">${u === '$' ? '$' : ''}<input type="number" data-a="${k}" min="0" step="${st}" value="${+(S.A[k] * mul).toFixed(4)}">${u && u !== '$' ? u : ''}</span></label>`).join('')}
      <label><span>Cost per email</span><span class="costin">$<input type="number" data-a="cost" min="0" step="0.01" value="${S.cost}"></span></label>
      <button type="button" class="linkbtn" id="aReset">Reset to defaults</button></div>`;
  }

  /* ---------------------------------------------------------------- fill */
  function fill(slot, html) { const s = el.querySelector(`[data-slot="${slot}"]`); if (s) s.innerHTML = html; }

  function update() {
    const r = S.result;
    if (!r || S.view === 'map') return;
    const k = S.k, b = Biz.m(r, S.basePlan, k), a = Biz.m(r, 'uplift', k), bp = PLAN[S.basePlan];
    const sld = $('#pbS');
    if (sld && document.activeElement !== sld) sld.value = k;
    if (sld) sld.style.setProperty('--p', ((k - 5) / 95 * 100) + '%');
    el.querySelectorAll('#pbBase [data-p]').forEach(x => x.setAttribute('aria-pressed', x.dataset.p === S.basePlan));
    fill('based', esc(bp.d) + '.');
    fill('k', k + '%');
    fill('kd', `${num(a.emailed)} of ${num(S.A.base)} customers, ranked by how much the email changes them.`);
    (S.view === 'cust' ? cust : ops)(r, b, a, k);
  }

  function cust(r, b, a, k) {
    fill('changes', changes([
      { label: 'Emails reaching customers', b: b.emailed, a: a.emailed, up: false, fmt: num, downWord: 'Reduced', upWord: 'Increased' },
      { label: 'Customers no longer emailed', tag: a.alone > b.alone ? 'Added' : 'Unchanged', good: a.alone > b.alone ? 'good' : 'neutral',
        detail: `${num(Math.max(0, a.alone - b.alone))} more customers left alone this campaign` },
      { label: 'Sleeping dogs on the do-not-email list', tag: b.dogs - a.dogs > 0.5 ? 'Added' : 'Unchanged', good: b.dogs - a.dogs > 0.5 ? 'good' : 'neutral',
        detail: b.dogs - a.dogs > 0.5 ? `${num(b.dogs - a.dogs)} customers the email would put off are no longer contacted` : 'No Sleeping dogs were being emailed under the comparison plan' },
      { label: 'Unwanted emails (to customers it doesn\'t change)', b: b.wasted, a: a.wasted, up: false, fmt: num, downWord: 'Removed' },
      { label: 'Extra purchases the email causes', b: b.extra, a: a.extra, up: true, fmt: num, downWord: 'Reduced', upWord: 'Increased' },
      { label: 'Purchase rate among emailed customers', b: b.rate, a: a.rate, up: true, fmt: v => pc(v, 2) },
      { label: 'Unsubscribes (synthetic)', b: b.unsubs, a: a.unsubs, up: false, fmt: num, downWord: 'Reduced' },
    ]));
    fill('kpis', `<div class="kpis">${[
      { label: 'Customers emailed', b: b.emailed, a: a.emailed, up: false, fmt: num, note: 'Inbox load across the list' },
      { label: 'Customers left alone', b: b.alone, a: a.alone, up: true, fmt: num },
      { label: 'Extra purchases caused', b: b.extra, a: a.extra, up: true, fmt: num, note: `${pc(a.share, 0)} of what emailing everyone causes` },
      { label: 'Customers who buy (total)', b: b.buyers, a: a.buyers, up: true, fmt: num, note: `${num(r.biz.p0_sum * S.A.base / r.n_test)} would buy with no email at all` },
      { label: 'Extra site visits caused', b: b.visits, a: a.visits, up: true, fmt: num },
      { label: 'Purchase rate, emailed customers', b: b.rate, a: a.rate, up: true, fmt: v => pc(v, 2), bench: BENCH.rate },
      { label: 'Emails that were relevant', b: b.relevance, a: a.relevance, up: true, fmt: v => pc(v, 0), note: 'Share sent to Persuadables', bench: BENCH.relevance },
      { label: 'Unwanted emails', b: b.wasted, a: a.wasted, up: false, fmt: num, note: 'Sent to Sure things, Lost causes, Sleeping dogs' },
      { label: 'Sleeping dogs emailed', b: b.dogs, a: a.dogs, up: false, fmt: num, note: 'Customers the email makes less likely to buy' },
      { label: 'Purchases lost to annoyance', b: b.lost, a: a.lost, up: false, fmt: v => v.toFixed(1), note: 'Predicted negative effect of emailing them' },
      { label: 'Unsubscribes', b: b.unsubs, a: a.unsubs, up: false, fmt: num, synth: true },
      { label: 'Unsubscribe rate per email', b: b.unsubRate, a: a.unsubRate, up: false, fmt: v => pc(v, 2), synth: true, bench: BENCH.unsub },
      { label: 'Spam complaints', b: b.complaints, a: a.complaints, up: false, fmt: v => v.toFixed(1), synth: true },
      { label: 'Subscribers kept', b: b.kept, a: a.kept, up: true, fmt: num, synth: true },
    ].map(kpi).join('')}</div>`);

    const steps = [['On the list', S.A.base, S.A.base], ['Emailed', b.emailed, a.emailed], ['Visited the site', b.visitors, a.visitors], ['Bought', b.buyers, a.buyers]];
    fill('funnel', `<div class="funnel">${steps.map(([n, x, y]) => {
      const mx = Math.max(x, y, 1), c = chg(x, y, n === 'Emailed' ? false : n === 'On the list' ? null : true, num);
      return `<div class="fs"><div class="fh"><b>${n}</b>${c.html}</div>
        <div class="fb"><span>Before</span><div class="track"><div class="fill" style="--c:#B8C2CF;width:${x / mx * 100}%"></div></div><span class="n">${num(x)}</span></div>
        <div class="fb"><span>After</span><div class="track"><div class="fill" style="--c:var(--green);width:${y / mx * 100}%"></div></div><span class="n">${num(y)}</span></div></div>`;
    }).join('')}</div><p class="note">Visits and purchases include customers who would have visited or bought anyway.</p>`);

    const ACT = ['Emailed first: the email changes their decision', 'Skipped where possible: they buy anyway', 'Skipped where possible: they won\'t buy either way', 'Left alone: the email puts them off'];
    fill('segs', `<table class="tbl"><thead><tr><th>Group</th><th class="r">Customers</th><th class="r">Emailed before</th><th class="r">After</th></tr></thead><tbody>${[0, 1, 2, 3].map(s => {
      const c = chg(b.segEmailed[s], a.segEmailed[s], s === 0 ? true : false, num);
      return `<tr><td><span class="nm"><i style="--c:${SEG[s].c}"></i>${SEG[s].n}</span><small>${ACT[s]}</small></td><td class="r num">${num(a.segAll[s])}</td>
        <td class="r num">${num(b.segEmailed[s])}</td><td class="r num">${num(a.segEmailed[s])}<br>${c.html}</td></tr>`;
    }).join('')}</tbody></table>`);

    const pb = profile(r, S.basePlan, k), pa = profile(r, 'uplift', k);
    const rows = [
      ['Predicted lift from the email', 'tau', v => pp(v, 2) + ' pts', true], ['Predicted visit lift', 'tauv', v => pp(v, 1) + ' pts', true],
      ['Chance to buy if emailed', 'p1', v => pc(v, 2), null], ['New customers', 'newbie', v => pc(v, 0), null],
      ['Months since last purchase', 'recency', v => v.toFixed(1), null], ['Spent in past year (median)', 'history', usd, null],
      ['Bought men\'s and women\'s', 'both', v => pc(v, 0), null], ['Web / Phone / Multichannel', null, null, null], ['Urban / Suburban / Rural', null, null, null],
    ];
    fill('profile', `<table class="tbl prof"><thead><tr><th></th><th class="r">${esc(PLAN[S.basePlan].n)}</th><th class="r">Causal plan</th><th class="r">Change</th></tr></thead><tbody>${rows.map(([n, f, fmt, up]) => {
      if (!f) {
        const keys = n.startsWith('Web') ? ['web', 'phone', 'multi'] : ['urban', 'sub', 'rural'];
        const t = o => keys.map(x => pc(o[x], 0)).join(' / ');
        return `<tr><td>${n}</td><td class="r num">${t(pb)}</td><td class="r num">${t(pa)}</td><td class="r num">${keys.map(x => { const d = (pa[x] - pb[x]) * 100; return (d >= 0 ? '+' : '−') + Math.abs(d).toFixed(0); }).join(' / ')} pts</td></tr>`;
      }
      return `<tr><td>${n}</td><td class="r num">${fmt(pb[f])}</td><td class="r num">${fmt(pa[f])}</td><td class="r">${chg(pb[f], pa[f], up, f === 'tau' || f === 'tauv' ? v => (v * 100).toFixed(2) + ' pts' : f === 'history' ? usd : f === 'recency' ? v => v.toFixed(1) : v => (v * 100).toFixed(1) + ' pts').html}</td></tr>`;
    }).join('')}</tbody></table>`);

    roll('rollC', S.rollC, b, a, { extra: ['Extra purchases', num], emailed: ['Emails received', num], unsubs: ['Unsubscribes (synthetic)', num], visits: ['Extra visits', num] });
  }

  function roll(id, cur, b, a, defs) {
    el.querySelectorAll(`#${id} [data-m]`).forEach(x => x.setAttribute('aria-pressed', x.dataset.m === cur));
    const [label, fmt] = defs[cur];
    fill('roll', rollSvg(b[cur], a[cur], fmt, label));
  }

  function ops(r, b, a, k) {
    const opt = Biz.optimal(r), q = r.qini, proven = q.lo > 0;
    const bud = $('#bud'); if (bud && document.activeElement !== bud && !bud.value) bud.value = Math.round(a.cost / 100) * 100 || 100;
    $('#optBtn').textContent = `Use the most profitable cut-off (${opt}%)`;
    const ACT = [['Send', 'good'], ['Skip: buys anyway', 'neutral'], ['Skip: won\'t buy', 'neutral'], ['Suppress', 'bad']];
    fill('decision', `<div class="dec">
      <div class="dmain"><div class="label">Recommended action</div>
        <p class="dline">Email the top <b>${k}%</b> by predicted lift: <b>${num(a.emailed)}</b> customers for <b>${usd(a.cost)}</b>.</p>
        <p class="dsub">Projected net profit <b>${usd(a.net)}</b> against ${usd(b.net)} for “${esc(PLAN[S.basePlan].n)}” ${chg(b.net, a.net, true, usd).html}${k === opt ? ' · this is the most profitable cut-off' : ` · most profitable cut-off is ${opt}% (${usd(Biz.m(r, 'uplift', opt).net)})`}</p>
        <div class="evid"><span class="badge ${r.gate_ok ? 'ok' : 'warn'}">${r.gate_ok ? '✓ Average effect matches the experiment' : '! Average effect differs from the experiment'}</span>
          <span class="badge ${proven ? 'ok' : 'warn'}">${proven ? '✓ Ranking beats random on held-out customers' : `! Ranking not yet proven on held-out customers (${(q.p_positive * 100).toFixed(0)}% confidence)`}</span></div></div>
      <table class="tbl"><thead><tr><th>Group</th><th>Decision</th><th class="r">Emailed</th><th class="r">Effect vs before</th></tr></thead><tbody>${[0, 1, 2, 3].map(s => {
        const saved = (b.segEmailed[s] - a.segEmailed[s]) * S.cost;
        const eff = s === 0 ? (b.segEmailed[s] - a.segEmailed[s] > 0.5 ? `${num(b.segEmailed[s] - a.segEmailed[s])} fewer reached` : 'all reached') : s === 3 ? `${num(Math.max(0, b.segEmailed[s] - a.segEmailed[s]))} protected` : (saved >= 0 ? `${usd(saved)} saved` : `${usd(-saved)} more spent`);
        return `<tr><td><span class="nm"><i style="--c:${SEG[s].c}"></i>${SEG[s].n}</span></td><td><span class="dtag ${ACT[s][1]}">${ACT[s][0]}</span></td>
          <td class="r num">${num(a.segEmailed[s])} / ${num(a.segAll[s])}</td><td class="r num">${eff}</td></tr>`;
      }).join('')}</tbody></table></div>`);

    fill('changes', changes([
      { label: 'Emails sent', b: b.emailed, a: a.emailed, up: false, fmt: num },
      { label: 'Campaign spend', b: b.cost, a: a.cost, up: false, fmt: usd },
      { label: 'Spend on emails that change nothing', b: b.wastedSpend, a: a.wastedSpend, up: false, fmt: usd, downWord: 'Removed' },
      { label: 'Extra revenue the campaign causes', b: b.revenue, a: a.revenue, up: true, fmt: usd },
      { label: 'Net profit from the campaign', b: b.net, a: a.net, up: true, fmt: usd },
      { label: 'Return on campaign spend', b: b.roi, a: a.roi, up: true, fmt: xx },
      { label: 'Per-customer send / skip decision', tag: 'Added', good: 'good', detail: `Every customer gets a predicted lift and a decision (${num(S.A.base)} customers scored)` },
      b.dogs - a.dogs > 0.5 ? { label: 'Suppression list', tag: 'Added', good: 'good', detail: `${num(b.dogs - a.dogs)} Sleeping dogs excluded from the send` } : null,
    ]));

    fill('kpis', `<div class="kpis">${[
      { label: 'Emails sent', b: b.emailed, a: a.emailed, up: false, fmt: num },
      { label: 'Campaign spend', b: b.cost, a: a.cost, up: false, fmt: usd },
      { label: 'Extra purchases', b: b.extra, a: a.extra, up: true, fmt: num, note: `${pc(a.share, 0)} of the gain from emailing everyone` },
      { label: 'Extra revenue', b: b.revenue, a: a.revenue, up: true, fmt: usd, note: `At ${usd(r.biz.aov)} per order (measured)` },
      { label: 'Gross profit', b: b.gross, a: a.gross, up: true, fmt: usd, synth: true, note: `At ${pc(S.A.margin, 0)} margin` },
      { label: 'Unsubscribe cost', b: b.unsubLoss, a: a.unsubLoss, up: false, fmt: usd, synth: true },
      { label: 'Net profit', b: b.net, a: a.net, up: true, fmt: usd, note: 'Gross profit − spend − unsubscribe cost' },
      { label: 'ROI', b: b.roi, a: a.roi, up: true, fmt: xx, note: 'Net profit per $1 of spend' },
      { label: 'Cost per extra purchase', b: b.cpa ?? 0, a: a.cpa ?? 0, up: false, fmt: usd2, bench: BENCH.cpa },
      { label: 'Revenue per email', b: b.rpe, a: a.rpe, up: true, fmt: usd2, bench: BENCH.rpe },
      { label: 'Wasted spend', b: b.wastedSpend, a: a.wastedSpend, up: false, fmt: usd, note: 'On emails to non-Persuadables' },
      { label: 'Spam complaint rate', b: b.complaintRate, a: a.complaintRate, up: false, fmt: v => pc(v, 3), synth: true, bench: BENCH.complaint },
    ].map(kpi).join('')}</div>`);

    fill('profit', profitSvg(r));

    const plans = ['everyone', 'random', 'rfm', 'response', 'uplift'].map(p => Biz.m(r, p, k));
    const bestNet = Math.max(...plans.map(p => p.net));
    fill('plans', `<table class="tbl plans"><thead><tr><th>Plan</th><th class="r">Emails</th><th class="r">Spend</th><th class="r">Extra purchases<small>projected</small></th><th class="r">Net profit<small>projected</small></th><th class="r">ROI</th><th class="r">Extra purchases<small>measured</small></th></tr></thead><tbody>${plans.map(p => `
      <tr class="${p.plan === 'uplift' ? 'me' : ''}"><td><span class="nm"><i style="--c:${PLAN[p.plan].c}"></i>${PLAN[p.plan].n}</span>${p.plan === S.basePlan ? '<span class="dtag neutral">before</span>' : ''}${p.plan === 'uplift' ? '<span class="dtag good">after</span>' : ''}${Math.abs(p.net - bestNet) < 1e-6 ? '<span class="dtag best">best</span>' : ''}</td>
        <td class="r num">${num(p.emailed)}</td><td class="r num">${usd(p.cost)}</td><td class="r num">${num(p.extra)}</td><td class="r num">${usd(p.net)}</td><td class="r num">${xx(p.roi)}</td><td class="r num muted">${num(p.mExtra)}</td></tr>`).join('')}</tbody></table>
      <p class="note">Projected columns use the causal model's per-customer estimates, so they show what each plan is expected to cause. The measured column is the same plan on held-out customers in the randomized experiment. With roughly 1 buyer in 110 it is noisy, so treat small gaps as ties.</p>`);

    roll('rollO', S.rollO, b, a, { net: ['Net profit', usd], cost: ['Campaign spend', usd], revenue: ['Extra revenue', usd], roi: ['ROI', xx] });
  }

  /* ---------------------------------------------------------------- view switching */
  function show(view) {
    S.view = view;
    $('#views').querySelectorAll('[data-v]').forEach(b => b.setAttribute('aria-selected', b.dataset.v === view));
    const stage = $('#stage'), on = view !== 'map';
    stage.classList.toggle('board-on', on); el.hidden = !on;
    if (on) { Inspector.close(); Tip.hide(); }
    if (!on) return;
    if (!S.result) {
      el.innerHTML = `<div class="bempty"><p>${view === 'cust' ? 'Customer impact' : 'Operations &amp; decisions'}</p><small>Run the causal analysis first. This panel compares the company before and after causal targeting.</small></div>`;
      return;
    }
    el.innerHTML = skeleton(view);
    el.classList.remove('enter'); void el.offsetWidth; el.classList.add('enter');
    el.scrollTop = 0;
    wire(view);
    update();
  }

  function wire(view) {
    $('#pbS').addEventListener('input', e => Results.setK(+e.target.value));
    $('#pbBase').onclick = e => { const x = e.target.closest('[data-p]'); if (x) { S.basePlan = x.dataset.p; update(); } };
    if (view === 'cust') {
      $('#rollC').onclick = e => { const x = e.target.closest('[data-m]'); if (x) { S.rollC = x.dataset.m; update(); } };
      return;
    }
    $('#rollO').onclick = e => { const x = e.target.closest('[data-m]'); if (x) { S.rollO = x.dataset.m; update(); } };
    $('#optBtn').onclick = () => Results.setK(Biz.optimal(S.result));
    $('#budBtn').onclick = () => {
      const v = Math.max(0, +$('#bud').value || 0), per = S.cost * S.A.base;
      Results.setK(Math.max(5, Math.min(100, per > 0 ? Math.floor(v / per * 100) : 100)));
    };
    el.querySelectorAll('[data-a]').forEach(inp => inp.addEventListener('change', () => {
      const key = inp.dataset.a, f = FIELDS.find(x => x[0] === key), v = Math.max(0, +inp.value || 0);
      if (key === 'cost') S.cost = v; else S.A[key] = f[2] === 100 ? v / 100 : key === 'base' ? Math.max(100, Math.round(v)) : v;
      Results.refresh();
    }));
    $('#aReset').onclick = () => { S.A = { ...SYN }; S.cost = 0.10; show('ops'); Results.refresh(); };
  }

  let lastW = 0;
  new ResizeObserver(() => { const w = el.clientWidth; if (w && Math.abs(w - lastW) > 4) { lastW = w; requestAnimationFrame(update); } }).observe(el);
  $('#views').addEventListener('click', e => { const b = e.target.closest('[data-v]'); if (b) show(b.dataset.v); });
  $('#views').addEventListener('keydown', e => {
    const v = ['map', 'cust', 'ops'], i = v.indexOf(S.view);
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      const n = v[(i + (e.key === 'ArrowRight' ? 1 : 2)) % 3]; show(n); $(`#views [data-v="${n}"]`).focus();
    }
  });
  return { update, show, reset() { if (S.view !== 'map') show(S.view); } };
})();

/* ============================================================== pipeline + run */
const Pipeline = (() => {
  const ol = $('#steps'), CHECK = '<svg viewBox="0 0 12 12"><path d="M2.5 6.3l2.4 2.4 4.6-5"/></svg>';
  function build(steps) {
    ol.innerHTML = steps.map(s => `<li class="step" data-id="${s.id}"><span class="ico">${CHECK}</span><div><h4>${esc(s.title)}</h4><p>${esc(s.hint || '')}</p></div><span class="ms"></span></li>`).join('');
  }
  const row = id => ol.querySelector(`[data-id="${id}"]`);
  return {
    build,
    running(id) { row(id).classList.add('running'); },
    done(id, detail, ms) { const r = row(id); r.classList.remove('running'); r.classList.add('done'); if (detail) r.querySelector('p').textContent = detail; r.querySelector('.ms').textContent = ms != null ? ms + ' ms' : ''; },
    reset() { ol.querySelectorAll('.step').forEach(r => { r.classList.remove('running', 'done'); r.querySelector('.ms').textContent = ''; }); },
  };
})();

const MIN_DWELL = 330;
async function run() {
  if (S.busy) return;
  S.busy = true;
  const btn = $('#run'), err = $('#error');
  btn.disabled = true; $('#runLabel').textContent = 'Analysing…'; err.hidden = true;
  Results.hide(); S.result = null; Boards.reset(); Field.reset(); Pipeline.reset(); Field.agitate(true);
  $('#stepsum').hidden = true; $('#pipeline').classList.remove('collapsed');
  try {
    const { id } = await api('/api/run', { learner: S.learner });
    const steps = S.meta.steps; let shown = 0, t0 = performance.now(), job = null, polling = true;
    (async () => { while (polling) { try { job = await api('/api/job?id=' + id); } catch (e) { job = { error: e.message, done: true, steps: [] }; } if (job.done) break; await new Promise(r => setTimeout(r, 100)); } })();
    Pipeline.running(steps[0].id);
    await new Promise(resolve => {
      const tick = setInterval(() => {
        if (job && job.error) { clearInterval(tick); return resolve(); }
        const st = job && job.steps[shown];
        if (st && st.state === 'done' && performance.now() - t0 >= MIN_DWELL) {
          Pipeline.done(st.id, st.detail, st.ms); shown++; t0 = performance.now();
          if (shown < steps.length) Pipeline.running(steps[shown].id);
        }
        if (shown >= steps.length && job.done) { clearInterval(tick); resolve(); }
      }, 60);
    });
    polling = false;
    if (job.error) throw new Error(job.error);
    S.result = job.result;
    Field.agitate(false);
    Field.load(job.result);
    Results.render(job.result);
    Boards.reset();
    $('#chipText').textContent = `${S.meta.dataset} · ${S.meta.customers.toLocaleString()} customers · ${job.learner}-learner`;
    const total = job.steps.reduce((a, x) => a + (x.ms || 0), 0);
    $('#sumText').textContent = `✓ ${steps.length} steps done in ${(total / 1000).toFixed(1)} s`;
    $('#stepsum').hidden = false; $('#pipeline').classList.add('collapsed'); $('#stepsToggle').textContent = 'Show steps';
    setTimeout(() => $('#results').scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' }), 120);
  } catch (e) {
    Field.agitate(false); Pipeline.reset();
    err.hidden = false; err.textContent = 'Something went wrong: ' + e.message + '. Check the terminal window running the app, then try again.';
  } finally {
    S.busy = false; btn.disabled = false; $('#runLabel').textContent = S.result ? 'Run again' : 'Run causal analysis';
  }
}

/* ============================================================== boot */
(async function boot() {
  try {
    S.meta = await api('/api/meta');
  } catch (e) {
    $('#error').hidden = false; $('#error').textContent = 'Could not load the experiment data: ' + e.message; return;
  }
  const m = S.meta, box = $('#learners');
  $('#chipText').textContent = `${m.dataset} · ${m.customers.toLocaleString()} customers`;
  box.innerHTML = m.learners.map(l => `<button type="button" role="radio" data-id="${l.id}" aria-checked="${l.id === S.learner}">${l.id}-learner</button>`).join('');
  const blurb = () => $('#blurb').textContent = m.learners.find(l => l.id === S.learner).blurb;
  const pick = id => { S.learner = id; box.querySelectorAll('button').forEach(b => b.setAttribute('aria-checked', b.dataset.id === id)); blurb(); };
  box.onclick = e => { const b = e.target.closest('button'); if (b && !S.busy) pick(b.dataset.id); };
  box.onkeydown = e => {
    const ids = m.learners.map(l => l.id), i = ids.indexOf(S.learner);
    if (e.key === 'ArrowRight') { pick(ids[(i + 1) % 3]); box.querySelector('[aria-checked=true]').focus(); }
    if (e.key === 'ArrowLeft') { pick(ids[(i + 2) % 3]); box.querySelector('[aria-checked=true]').focus(); }
  };
  blurb(); Pipeline.build(m.steps);
  $('#run').onclick = run;
  $('#stepsToggle').onclick = () => { const c = $('#pipeline').classList.toggle('collapsed'); $('#stepsToggle').textContent = c ? 'Show steps' : 'Hide steps'; };
})();
})();
