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

    <div class="card" style="--i:1"><h3>Who should get the email?</h3><p class="cap">Drag to change how many customers you email. The map updates.</p>
      <div class="slider-row"><strong id="kv"></strong><span id="kt"></span></div>
      <input id="ks" type="range" min="5" max="100" step="1" value="${S.k}" aria-label="Share of customers to email">
      <div id="curve">${curveSvg(r, S.k)}</div>
      <div class="cmp" id="cmp"></div>
      <div class="money" id="money"></div>
      <div class="costrow"><span>Assumed cost per email</span><span class="costin">$<input id="cin" type="number" min="0" step="0.01" value="${S.cost}" aria-label="Cost per email in dollars"></span></div>
      <p id="verdict" class="verdictline"></p>
      <p class="note">Per 10,000 customers. <button class="linkbtn" id="best" type="button">Jump to best cut-off on this data (${best}%)</button> It is picked using noisy data, so don't read it as exact.</p>
    </div>

    <div class="card" style="--i:2"><h3>Four kinds of customer</h3><p class="cap">Diamond is what the model predicted. Dot and bar are what actually happened to held-out customers.</p>
      ${segs.map(g => `<div style="margin-bottom:14px"><span class="tag" style="--c:${SEG[g.i].c};white-space:nowrap"><i></i>${SEG[g.i].n} · ${g.n ? (g.share * 100).toFixed(0) + '%' : '0%'}</span>
        <div style="font:400 12px var(--font-mono);color:var(--ink-2);margin:6px 0 2px">${g.obs == null ? 'no one here' : `predicted ${pp(g.pred)} · measured ${pp(g.obs)} (${pp(g.lo, 1)} to ${pp(g.hi, 1)}) pts`}</div>${whisker(g)}</div>`).join('')}
      <p class="note">Axis runs −2.5 to +2.5 points. Wide bars mean too few buyers to be sure. That is the honest limit of this data.</p></div>

    <div class="card" style="--i:3"><h3>Do the top-ranked respond more?</h3><p class="cap">Customers split into 10 equal groups, most promising first. Bars are measured lift; dashed line is predicted.</p>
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
      Field.setPolicy(k);
    };
    ks.addEventListener('input', upd); upd();
    $('#best').onclick = () => { ks.value = Math.max(5, best); upd(); };
  }
  return { render, hide() { el.hidden = true; el.innerHTML = ''; } };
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
  Results.hide(); Field.reset(); Pipeline.reset(); Field.agitate(true);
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
