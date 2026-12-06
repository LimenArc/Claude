/* The live neural web: the chat model's layers as rings along a spine, drawn from the real per-word trace the Fold
   streams with each word (layer activity, top MLP neurons, each layer's push on the word, attention per earlier word).
   Same geometry and colours as the Android app. Drag to turn, pinch to zoom, two-finger twist to roll, tap to pick. */
'use strict';

const Web3D = (() => {
  const RING = 64, AMB = 40, LEN = 10, R = 2.5, CAM = 15;
  const INK = { attn: [167, 139, 255], lin: [62, 224, 240], gold: [255, 196, 107], neg: [255, 111, 174], spine: [190, 205, 255] };
  const kindInk = k => (k === 1 ? INK.lin : INK.attn);
  const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
  const mixW = (c, f) => [c[0] + (255 - c[0]) * f, c[1] + (255 - c[1]) * f, c[2] + (255 - c[2]) * f].map(Math.round);
  const hash01 = (x, s) => { let h = (x * 374761393 + s * 668265263) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };

  let cv, ctx, dpr = 1, W = 0, H = 0, raf = 0, last = 0;
  const cam = { yaw: -0.62, pitch: 0.30, roll: 0, zoom: 1, touched: 0 };
  let kinds = new Array(24).fill(0).map((_, l) => ((l + 1) % 4 ? 1 : 0)), trace = null, geo = null, pulseAt = -1e9, sel = -1;
  let onPick = () => {}, threads = true;

  function build() {
    const L = Math.max(1, kinds.length);
    const g = { L, act: new Float32Array(L), dla: new Float32Array(L), res: new Float32Array(L), n: [], has: false };
    const t = trace;
    if (t && t.L === L) {
      const add = Array.from({ length: L }, (_, l) => Math.log(1 + t.mix[l] + t.mlp[l]));
      const am = Math.max(1e-6, ...add), rm = Math.max(1e-6, ...t.res), dm = Math.max(1e-6, ...t.dla.slice(0, L).map(Math.abs));
      for (let l = 0; l < L; l++) { g.act[l] = add[l] / am; g.res[l] = t.res[l] / rm; g.dla[l] = t.dla[l] / dm; }
      let gm = 1e-6; t.a.forEach(r => r.forEach(v => { gm = Math.max(gm, Math.abs(v)); }));
      for (let l = 0; l < L; l++) for (let j = 0; j < t.K; j++) {
        const id = t.n[l][j], v = t.a[l][j];
        g.n.push({ l, j, id, ang: hash01(id, 7) * Math.PI * 2, rf: .62 + .38 * hash01(id, 13), s: Math.sqrt(Math.abs(v) / gm), neg: v < 0, sx: 0, sy: 0 });
      }
      g.has = true;
    }
    g.rx = Array.from({ length: L }, (_, l) => (L === 1 ? 0 : -LEN / 2 + LEN * l / (L - 1)));
    g.pr = new Float32Array(L * RING * 3); g.cx = new Float32Array(L); g.cy = new Float32Array(L);
    geo = g;
  }

  function project(areaW, areaH) {
    const g = geo, cy0 = Math.cos(cam.yaw), sy0 = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const cr = Math.cos(cam.roll), sr = Math.sin(cam.roll);
    const top = areaH > 200 ? 34 : 0, f = Math.min(areaW * .8 * CAM / (LEN + 2), (areaH - top) * .78 * CAM / (2 * R + 1.4)) * cam.zoom, cx = areaW / 2, cy = top + (areaH - top) / 2;
    const out = [0, 0, 0];
    const put = (x, y, z) => {
      const x1 = x * cy0 - z * sy0, z1 = x * sy0 + z * cy0, y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp, k = f / (CAM + z2);
      const px = x1 * k, py = -y2 * k;
      out[0] = cx + px * cr - py * sr; out[1] = cy + px * sr + py * cr; out[2] = CAM / (CAM + z2); return out;
    };
    for (let l = 0; l < g.L; l++) {
      for (let i = 0; i < RING; i++) { const a = 2 * Math.PI * i / RING; put(g.rx[l], R * Math.cos(a), R * Math.sin(a)); g.pr.set(out, (l * RING + i) * 3); }
      put(g.rx[l], 0, 0); g.cx[l] = out[0]; g.cy[l] = out[1];
    }
    for (const n of g.n) { const r = R * n.rf; put(g.rx[n.l], r * Math.cos(n.ang), r * Math.sin(n.ang)); n.sx = out[0]; n.sy = out[1]; }
  }

  function draw(now) {
    if (!cv) return;
    const rw = cv.clientWidth, rh = cv.clientHeight;
    if (rw !== W || rh !== H) { W = rw; H = rh; dpr = Math.min(2, window.devicePixelRatio || 1); cv.width = W * dpr; cv.height = H * dpr; }
    if (last && now - cam.touched > 2500) cam.yaw += (now - last) / 1000 * .07;
    last = now;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const strip = threads && trace && H > 260 ? Math.min(H * .26, 96) : 0;
    const aH = H - strip;
    project(W, aH);
    const g = geo, L = g.L, since = (now - pulseAt) / 1000;
    const head = since / .45 * (L + 3) - 1.5;
    const wave = l => { const d = l - head; return since > 1.4 ? 0 : Math.exp(-d * d / 3); };

    ctx.lineCap = 'round';
    // spine
    for (let l = 0; l < L - 1; l++) {
      const w = 1.2 + 2.6 * (g.has ? g.res[l] : .3), gl = wave(l);
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = rgba(INK.spine, .1 + .18 * gl); ctx.lineWidth = w + 6;
      ctx.beginPath(); ctx.moveTo(g.cx[l], g.cy[l]); ctx.lineTo(g.cx[l + 1], g.cy[l + 1]); ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
      ctx.strokeStyle = rgba(INK.spine, .35 + .5 * gl); ctx.lineWidth = w * .5;
      ctx.beginPath(); ctx.moveTo(g.cx[l], g.cy[l]); ctx.lineTo(g.cx[l + 1], g.cy[l + 1]); ctx.stroke();
    }
    // rings
    for (let l = 0; l < L; l++) {
      let depth = 0; const o0 = l * RING * 3;
      for (let i = 0; i < RING; i++) depth += g.pr[o0 + i * 3 + 2];
      depth /= RING;
      const fog = Math.max(.25, Math.min(1, (depth - .75) / .6));
      const wv = wave(l), act = g.has ? g.act[l] : .25, isSel = l === sel;
      const a = Math.min(1, (.1 + .55 * act + .45 * wv + (isSel ? .45 : 0)) * fog);
      const col = mixW(kindInk(kinds[l]), Math.min(.7, wv * .5 + (isSel ? .3 : 0)));
      ctx.beginPath();
      for (let i = 0; i <= RING; i++) { const o = o0 + (i % RING) * 3; i ? ctx.lineTo(g.pr[o], g.pr[o + 1]) : ctx.moveTo(g.pr[o], g.pr[o + 1]); }
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = rgba(col, a * .35); ctx.lineWidth = (5 + 6 * wv) * depth; ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
      ctx.strokeStyle = rgba(col, a); ctx.lineWidth = (isSel ? 2.2 : 1.2) * depth; ctx.stroke();
      if (g.has && g.dla[l] > .35) {
        const rr = Math.max(Math.hypot(g.pr[o0] - g.cx[l], g.pr[o0 + 1] - g.cy[l]), Math.hypot(g.pr[o0 + 48] - g.cx[l], g.pr[o0 + 49] - g.cy[l])) * 1.25;
        const gr = ctx.createRadialGradient(g.cx[l], g.cy[l], 0, g.cx[l], g.cy[l], rr);
        gr.addColorStop(0, rgba(INK.gold, .3 * g.dla[l] * fog)); gr.addColorStop(1, rgba(INK.gold, 0));
        ctx.globalCompositeOperation = 'lighter'; ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(g.cx[l], g.cy[l], rr, 0, 7); ctx.fill();
        ctx.globalCompositeOperation = 'source-over';
      }
      // ambient units
      ctx.fillStyle = 'rgba(255,255,255,.09)';
      for (let i = 0; i < AMB; i++) {
        const o = o0 + Math.floor(i * RING / AMB) * 3, f = .55 + .4 * hash01(l * 97 + i, 3);
        ctx.fillRect(g.cx[l] + (g.pr[o] - g.cx[l]) * f - .8, g.cy[l] + (g.pr[o + 1] - g.cy[l]) * f - .8, 1.6, 1.6);
      }
    }
    // neurons
    if (g.has) for (const n of g.n) {
      if (n.s < .06 || (n.j >= 6 && L > 16 && W < 700)) continue;
      const wv = wave(n.l), inten = Math.min(1, n.s * (.55 + .45 * g.act[n.l]) + wv * .6 * n.s);
      const col = mixW(n.neg ? INK.neg : kindInk(kinds[n.l]), Math.min(.8, .25 + .5 * wv)), r = 1.6 + 3.6 * n.s;
      ctx.globalCompositeOperation = 'lighter';
      if (n.j < 10) { ctx.strokeStyle = rgba(col, .1 + .28 * inten); ctx.lineWidth = .8; ctx.beginPath(); ctx.moveTo(n.sx, n.sy); ctx.lineTo(g.cx[n.l], g.cy[n.l]); ctx.stroke(); }
      ctx.fillStyle = rgba(col, .13 * inten); ctx.beginPath(); ctx.arc(n.sx, n.sy, r * 2.3, 0, 7); ctx.fill();
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = rgba(col, .55 + .45 * inten); ctx.beginPath(); ctx.arc(n.sx, n.sy, r * .62, 0, 7); ctx.fill();
    }
    // the signal bead
    if (since < 1.2 && L > 1) {
      const pos = Math.max(0, Math.min(L - 1, head)), l0 = Math.min(L - 2, Math.floor(pos)), fr = pos - l0;
      const x = g.cx[l0] + (g.cx[l0 + 1] - g.cx[l0]) * fr, y = g.cy[l0] + (g.cy[l0 + 1] - g.cy[l0]) * fr, fade = Math.max(0, Math.min(1, 1.2 - since));
      const gr = ctx.createRadialGradient(x, y, 0, x, y, 22);
      gr.addColorStop(0, `rgba(255,255,255,${.9 * fade})`); gr.addColorStop(.45, rgba(INK.gold, .35 * fade)); gr.addColorStop(1, rgba(INK.gold, 0));
      ctx.globalCompositeOperation = 'lighter'; ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(x, y, 22, 0, 7); ctx.fill(); ctx.globalCompositeOperation = 'source-over';
    }
    // labels
    if (L > 1) {
      ctx.font = '500 10px "JB Mono", ui-monospace, monospace'; ctx.fillStyle = '#6f7894'; ctx.textAlign = 'center';
      const lab = (l, s) => { const o = l * RING * 3, rr = Math.hypot(g.pr[o] - g.cx[l], g.pr[o + 1] - g.cy[l]); ctx.fillText(s, g.cx[l], Math.min(aH - 4, g.cy[l] + rr + 16)); };
      lab(0, 'LAYER 1'); lab(L - 1, 'LAYER ' + L);
    }
    if (strip) drawThreads(0, H - strip, W, strip, since);
    raf = requestAnimationFrame(draw);
  }

  function drawThreads(x0, y0, w, h, since) {
    const t = trace, L = t.L;
    const layers = sel >= 0 && sel < L && t.kind[sel] === 0 ? [sel] : [...Array(L).keys()].filter(l => t.kind[l] === 0);
    ctx.textAlign = 'left';
    if (!layers.length) {
      ctx.font = '400 12px Inter, system-ui'; ctx.fillStyle = '#6f7894'; ctx.textAlign = 'center';
      ctx.fillText('Linear-attention layer: no per-word attention weights to show.', x0 + w / 2, y0 + h / 2); return;
    }
    const wts = new Float32Array(t.W);
    for (const l of layers) { const row = t.at[l] || []; for (let i = 0; i < t.W; i++) wts[i] += row[i] || 0; }
    for (let i = 0; i < t.W; i++) wts[i] /= layers.length;
    const wm = Math.max(1e-6, ...wts), baseY = y0 + h - 14;
    ctx.font = '700 13px Inter, system-ui';
    const outS = Web3D.word(t.text).slice(0, 18) || '·', outW = ctx.measureText(outS).width, outX = x0 + w - outW - 14;
    const tx = outX + outW / 2, ty = baseY - 14;
    ctx.font = '500 12px Inter, system-ui';
    let x = outX - 22; const placed = [];
    for (let i = t.W - 1; i >= 0 && x > x0 + 10; i--) {
      const s = t.ctx[i]; if (!s && i !== t.W - 1) continue;
      const lab = Web3D.word(s).slice(0, 14) || '·', ww = ctx.measureText(lab).width;
      if (x - ww < x0 + 6) break;
      placed.push([i, x - ww / 2, ww, lab]); x -= ww + 10;
    }
    const grow = Math.max(0, Math.min(1, since / .5));
    for (const [i, cx] of placed) {
      const v = wts[i] / wm; if (v < .03) continue;
      const fx = cx, fy = baseY - 16, hh = (h - 34) * (.35 + .65 * Math.min(1, Math.abs(tx - fx) / (w * .6)));
      const gr = ctx.createLinearGradient(fx, 0, tx, 0), a = (.15 + .85 * v) * grow;
      gr.addColorStop(0, rgba(INK.attn, a)); gr.addColorStop(1, rgba(INK.gold, a));
      ctx.strokeStyle = gr;
      ctx.beginPath(); ctx.moveTo(fx, fy); ctx.bezierCurveTo(fx, fy - hh, tx, ty - hh, tx, ty);
      ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = .25; ctx.lineWidth = (1 + 5 * v) * 2.2; ctx.stroke();
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1; ctx.lineWidth = .8 + 2.4 * v; ctx.stroke();
    }
    for (const [i, cx, ww, lab] of placed) {
      const v = wts[i] / wm, c = mixW([111, 120, 148], v);
      ctx.fillStyle = rgba(c, 1); ctx.fillText(lab, cx - ww / 2, baseY);
    }
    ctx.font = '700 13px Inter, system-ui'; ctx.fillStyle = rgba(INK.gold, 1); ctx.fillText(outS, outX, baseY);
  }

  function pick(px, py) {
    const g = geo, slop = 26;
    let best = null, bd = slop;
    for (const n of g.n) if (n.s > .15) { const d = Math.hypot(n.sx - px, n.sy - py); if (d < bd) { bd = d; best = n; } }
    if (best) return { layer: best.l, slot: best.j };
    let bl = -1, bdl = slop * 1.3;
    for (let l = 0; l < g.L; l++) for (let i = 0; i < RING; i += 2) { const o = (l * RING + i) * 3, d = Math.hypot(g.pr[o] - px, g.pr[o + 1] - py); if (d < bdl) { bdl = d; bl = l; } }
    return bl >= 0 ? { layer: bl } : null;
  }

  function gestures() {
    const pts = new Map(); let start = null, moved = false;
    cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); moved = false; start = [e.clientX, e.clientY]; cam.touched = performance.now(); });
    cv.addEventListener('pointermove', e => {
      if (!pts.has(e.pointerId)) return;
      const prev = pts.get(e.pointerId), cur = [e.clientX, e.clientY];
      if (pts.size === 1) {
        cam.yaw += (cur[0] - prev[0]) / Math.max(1, W) * 3.2;
        cam.pitch = Math.max(-1.3, Math.min(1.3, cam.pitch + (cur[1] - prev[1]) / Math.max(1, H) * 2.4));
      } else if (pts.size === 2) {
        const other = [...pts.entries()].find(([k]) => k !== e.pointerId)[1];
        const d0 = Math.hypot(prev[0] - other[0], prev[1] - other[1]), d1 = Math.hypot(cur[0] - other[0], cur[1] - other[1]);
        if (d0 > 0) cam.zoom = Math.max(.55, Math.min(3.2, cam.zoom * d1 / d0));
        const a0 = Math.atan2(prev[1] - other[1], prev[0] - other[0]), a1 = Math.atan2(cur[1] - other[1], cur[0] - other[0]);
        cam.roll += a1 - a0;
      }
      pts.set(e.pointerId, cur); cam.touched = performance.now();
      if (start && Math.hypot(cur[0] - start[0], cur[1] - start[1]) > 8) moved = true;
    });
    const up = e => {
      if (pts.size === 1 && !moved) { const r = cv.getBoundingClientRect(); onPick(pick(e.clientX - r.left, e.clientY - r.top)); }
      pts.delete(e.pointerId);
    };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', e => pts.delete(e.pointerId));
    cv.addEventListener('gesturestart', e => e.preventDefault()); // Safari: keep pinch on the canvas, not the page
  }

  return {
    init(canvas, pickCb) { cv = canvas; ctx = cv.getContext('2d'); onPick = pickCb || onPick; build(); gestures(); if (!raf) raf = requestAnimationFrame(draw); },
    setKinds(k) { if (k && k.length && (!trace || trace.L !== k.length)) { kinds = k.slice(); build(); } },
    show(t, fire) { trace = t || null; if (t) kinds = t.kind.slice(); build(); if (fire) pulseAt = performance.now(); },
    select(l) { sel = l == null ? -1 : l; },
    get trace() { return trace; },
    get kinds() { return kinds; },
    word: s => (s || '').replace(/\n/g, '↵').replace(/\t/g, ' ').trim() || (s ? '␣' : ''),
  };
})();
