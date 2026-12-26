/* The live neural web: the chat model's layers as rings along a spine, drawn from the real per-word trace the Fold
   streams with each word (layer activity, top MLP neurons, each layer's push on the word, attention per earlier word,
   how sharply each attention head focused). Same geometry and colours as the Android app.
   Drag to turn, pinch to zoom (pinch far in to fly into a layer), double-tap a ring to fly to it and see its heads,
   tap to pick, press and hold to switch a part off. Light keeps flowing down the spine; faster while the model writes. */
'use strict';

const Web3D = (() => {
  const RING = 64, AMB = 40, LEN = 10, R = 2.5, CAM = 15;
  const INK = { attn: [167, 139, 255], lin: [62, 224, 240], gold: [255, 196, 107], neg: [255, 111, 174], spine: [221, 230, 255], dead: [58, 66, 86], knock: [255, 84, 112], steer: [255, 154, 60] };
  const kindInk = k => (k === 1 ? INK.lin : INK.attn);
  const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
  const mix = (a, b, f) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  const mixW = (c, f) => mix(c, [255, 255, 255], f);
  const hash01 = (x, s) => { let h = (x * 374761393 + s * 668265263) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };

  let cv, ctx, dpr = 1, W = 0, H = 0, raf = 0, last = 0, flow = 0;
  const cam = { yaw: -0.62, pitch: 0.30, roll: 0, zoom: 1, cx: 0, focus: -1, touched: 0 };
  let kinds = new Array(24).fill(0).map((_, l) => ((l + 1) % 4 ? 1 : 0)), trace = null, geo = null, pulseAt = -1e9, sel = -1, selHead = -1;
  let onPick = () => {}, onHold = () => {}, threads = true, busy = false, heads = 0;
  let knocked = new Map(), knockedHeads = new Set(), steer = [];
  const ringX = (l, L) => (L <= 1 ? 0 : -LEN / 2 + LEN * l / (L - 1));

  function build() {
    const L = Math.max(1, kinds.length), t = trace;
    const H0 = t && t.H ? t.H : heads;
    const g = { L, H: H0, act: new Float32Array(L), dla: new Float32Array(L), res: new Float32Array(L), n: [], has: false, hs: new Float32Array(L * Math.max(1, H0)) };
    if (t && t.L === L) {
      const add = Array.from({ length: L }, (_, l) => Math.log(1 + t.mix[l] + t.mlp[l]));
      const am = Math.max(1e-6, ...add), rm = Math.max(1e-6, ...t.res), dm = Math.max(1e-6, ...t.dla.slice(0, L).map(Math.abs));
      for (let l = 0; l < L; l++) { g.act[l] = add[l] / am; g.res[l] = t.res[l] / rm; g.dla[l] = t.dla[l] / dm; }
      let gm = 1e-6; t.a.forEach(r => r.forEach(v => { gm = Math.max(gm, Math.abs(v)); }));
      for (let l = 0; l < L; l++) for (let j = 0; j < t.K; j++) {
        const id = t.n[l][j], v = t.a[l][j];
        g.n.push({ l, j, id, ang: hash01(id, 7) * Math.PI * 2, rf: .62 + .33 * hash01(id, 13), s: Math.sqrt(Math.abs(v) / gm), neg: v < 0, sx: 0, sy: 0 });
      }
      if (t.hs) for (let l = 0; l < L; l++) if (t.hs[l]) for (let h = 0; h < H0; h++) g.hs[l * H0 + h] = Math.sqrt(t.hs[l][h] || 0);
      g.has = true;
    }
    g.rx = Array.from({ length: L }, (_, l) => ringX(l, L));
    g.pr = new Float32Array(L * RING * 3); g.cx = new Float32Array(L); g.cy = new Float32Array(L); g.rr = new Float32Array(L); g.dep = new Float32Array(L);
    g.hx = new Float32Array(L * Math.max(1, H0)); g.hy = new Float32Array(L * Math.max(1, H0)); g.hd = new Float32Array(L * Math.max(1, H0));
    geo = g;
  }
  const headAngle = (h, H) => 2 * Math.PI * (h + .5) / Math.max(1, H) - Math.PI / 2;

  function project(areaW, areaH) {
    const g = geo, cy0 = Math.cos(cam.yaw), sy0 = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const cr = Math.cos(cam.roll), sr = Math.sin(cam.roll);
    const top = areaH > 200 ? 34 : 0, f = Math.min(areaW * .84 * CAM / (LEN + 2), (areaH - top) * .78 * CAM / (2 * R + 1.4)) * cam.zoom, cx = areaW / 2, cy = top + (areaH - top) / 2;
    const out = [0, 0, 0];
    const put = (x, y, z) => {
      const xx = x - cam.cx;
      const x1 = xx * cy0 - z * sy0, z1 = xx * sy0 + z * cy0, y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp, zz = Math.max(CAM + z2, .8), k = f / zz;
      const px = x1 * k, py = -y2 * k;
      out[0] = cx + px * cr - py * sr; out[1] = cy + px * sr + py * cr; out[2] = CAM / zz; return out;
    };
    for (let l = 0; l < g.L; l++) {
      for (let i = 0; i < RING; i++) { const a = 2 * Math.PI * i / RING; put(g.rx[l], R * Math.cos(a), R * Math.sin(a)); g.pr.set(out, (l * RING + i) * 3); }
      put(g.rx[l], 0, 0); g.cx[l] = out[0]; g.cy[l] = out[1]; g.dep[l] = out[2];
      let rr = 0; for (let i = 0; i < RING; i += 8) { const o = (l * RING + i) * 3; rr = Math.max(rr, Math.hypot(g.pr[o] - g.cx[l], g.pr[o + 1] - g.cy[l])); }
      g.rr[l] = rr;
      if (g.H > 0 && kinds[l] === 0) for (let h = 0; h < g.H; h++) {
        const a = headAngle(h, g.H); put(g.rx[l], R * 1.13 * Math.cos(a), R * 1.13 * Math.sin(a));
        g.hx[l * g.H + h] = out[0]; g.hy[l * g.H + h] = out[1]; g.hd[l * g.H + h] = out[2];
      }
    }
    for (const n of g.n) { const r = R * n.rf; put(g.rx[n.l], r * Math.cos(n.ang), r * Math.sin(n.ang)); n.sx = out[0]; n.sy = out[1]; }
  }

  function step(dt, now) {
    flow += dt * (busy ? 1 : .28);
    const idle = now - cam.touched > 2500, k = 1 - Math.exp(-dt * 4.5), L = geo.L;
    if (cam.focus >= 0 && cam.focus < L) {
      cam.cx += (ringX(cam.focus, L) - cam.cx) * k;
      if (idle) { cam.yaw += (-1.32 - cam.yaw) * k; cam.pitch += (.12 - cam.pitch) * k; cam.roll += (0 - cam.roll) * k; }
      if (!cam.touched) cam.zoom += (2.4 - cam.zoom) * k;
    } else {
      cam.cx += (0 - cam.cx) * k;
      if (!cam.touched) cam.zoom += (1 - cam.zoom) * k;
      // Idle at home: sway gently around the side view. Never drift to looking straight down the spine,
      // where every ring stacks on top of the others and the glow washes out.
      if (idle) {
        const ty = -0.62 + .42 * Math.sin(now * .00022), dy = Math.atan2(Math.sin(ty - cam.yaw), Math.cos(ty - cam.yaw));
        cam.yaw += dy * k * .5; cam.pitch += (.30 - cam.pitch) * k * .5; cam.roll += (0 - cam.roll) * k * .5;
      }
    }
  }

  let lite = false, lastPaint = 0;
  function draw(now) {
    if (!cv) return;
    // Smooth mode: about 30 frames a second, and nothing at all while the web is off screen or the tab is hidden.
    if (lite && (document.hidden || cv.clientWidth === 0 || now - lastPaint < 32)) { raf = requestAnimationFrame(draw); return; }
    if (!lite && (document.hidden || cv.clientWidth === 0)) { raf = requestAnimationFrame(draw); return; }
    lastPaint = now;
    const rw = cv.clientWidth, rh = cv.clientHeight;
    const cap = lite ? 1.25 : 2;
    if (rw !== W || rh !== H || dpr !== Math.min(cap, window.devicePixelRatio || 1)) { W = rw; H = rh; dpr = Math.min(cap, window.devicePixelRatio || 1); cv.width = W * dpr; cv.height = H * dpr; }
    const dt = last ? Math.min(.05, (now - last) / 1000) : 0; last = now;
    step(dt, now);
    const t = now / 1000;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const strip = threads && trace && H > 260 ? Math.min(H * .26, 100) : 0;
    const aH = H - strip;
    project(W, aH);
    const g = geo, L = g.L, since = (now - pulseAt) / 1000, focus = cam.focus;
    const head = since / .45 * (L + 3) - 1.5;
    const wave = l => { const d = l - head; return since > 1.4 ? 0 : Math.exp(-d * d / 3); };
    const fogOf = l => Math.max(.22, Math.min(1, (g.dep[l] - .75) / .6)) * (focus >= 0 && l !== focus ? .3 : 1);
    const kb = l => knocked.get(l) || 0;
    ctx.lineCap = 'round';
    const add = () => { ctx.globalCompositeOperation = 'lighter'; }, over = () => { ctx.globalCompositeOperation = 'source-over'; };
    const glow = (x, y, r, c, a) => { const gr = ctx.createRadialGradient(x, y, 0, x, y, r); gr.addColorStop(0, rgba(c, a)); gr.addColorStop(1, rgba(c, 0)); add(); ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); over(); };

    // bloom behind the three busiest layers
    if (g.has) {
      const top = [...Array(L).keys()].sort((a, b) => (g.act[b] + Math.max(0, g.dla[b]) * .6) - (g.act[a] + Math.max(0, g.dla[a]) * .6)).slice(0, 3);
      for (const l of top) glow(g.cx[l], g.cy[l], g.rr[l] * 2.1, g.dla[l] > .35 ? INK.gold : kindInk(kinds[l]), .2 * (.8 + .2 * Math.sin(t * 1.7 + l)) * fogOf(l));
    }
    // spine
    for (let l = 0; l < L - 1; l++) {
      const w = 1.2 + 2.6 * (g.has ? g.res[l] : .3), gl = wave(l);
      add(); ctx.strokeStyle = rgba(INK.spine, .1 + .18 * gl); ctx.lineWidth = w + 6;
      ctx.beginPath(); ctx.moveTo(g.cx[l], g.cy[l]); ctx.lineTo(g.cx[l + 1], g.cy[l + 1]); ctx.stroke();
      over(); ctx.strokeStyle = rgba(INK.spine, .3 + .5 * gl); ctx.lineWidth = w * .5;
      ctx.beginPath(); ctx.moveTo(g.cx[l], g.cy[l]); ctx.lineTo(g.cx[l + 1], g.cy[l + 1]); ctx.stroke();
    }
    // flowing light down the spine
    if (L > 1) for (let i = 0; i < 46; i++) {
      const u = (flow * .55 + i / 46 + hash01(i, 5) * .02) % 1, pos = u * (L - 1), l0 = Math.min(L - 2, Math.floor(pos)), fr = pos - l0;
      const x = g.cx[l0] + (g.cx[l0 + 1] - g.cx[l0]) * fr, y = g.cy[l0] + (g.cy[l0 + 1] - g.cy[l0]) * fr;
      const s = g.has ? .35 + .65 * (g.res[l0] * (1 - fr) + g.res[l0 + 1] * fr) : .35, fade = Math.max(0, Math.sin(u * Math.PI));
      const col = kb(l0) === 3 && fr > .5 ? INK.dead : mix(INK.spine, INK.gold, u), r = (2.2 + 2.6 * s) * g.dep[l0];
      add(); ctx.fillStyle = rgba(col, .16 * s * fade); ctx.beginPath(); ctx.arc(x, y, r * 3, 0, 7); ctx.fill();
      over(); ctx.fillStyle = rgba(col, (.45 + .5 * s) * fade); ctx.beginPath(); ctx.arc(x, y, r * .55, 0, 7); ctx.fill();
    }
    // rings
    for (let l = 0; l < L; l++) {
      const o0 = l * RING * 3, fog = fogOf(l), k = kb(l);
      const wv = wave(l), act = g.has ? g.act[l] : .25, isSel = l === sel || l === focus, br = .85 + .15 * Math.sin(t * 2.1 + l * .7);
      const a = Math.min(1, (.1 + .55 * act * br + .45 * wv + (isSel ? .45 : 0)) * fog * (k === 3 ? .5 : 1));
      const col = mixW(k === 3 ? INK.dead : kindInk(kinds[l]), Math.min(.7, wv * .5 + (isSel ? .3 : 0)));
      ctx.beginPath();
      for (let i = 0; i <= RING; i++) { const o = o0 + (i % RING) * 3; i ? ctx.lineTo(g.pr[o], g.pr[o + 1]) : ctx.moveTo(g.pr[o], g.pr[o + 1]); }
      add(); ctx.strokeStyle = rgba(col, a * .35); ctx.lineWidth = (5 + 6 * wv + 3 * act) * g.dep[l]; ctx.setLineDash([]); ctx.stroke();
      over(); ctx.strokeStyle = rgba(col, a); ctx.lineWidth = (isSel ? 2.2 : 1.2) * g.dep[l]; if (k) ctx.setLineDash([6, 5]); ctx.stroke(); ctx.setLineDash([]);
      if (g.has && g.dla[l] > .35 && k !== 3) glow(g.cx[l], g.cy[l], g.rr[l] * 1.25, INK.gold, .3 * g.dla[l] * fog);
      if (k) {
        // The whole ring turns red and pulses slowly, so a switched-off layer reads from across the web.
        const pulse = .7 + .3 * Math.sin(now * .0024 + l);
        ctx.beginPath();
        for (let i = 0; i <= RING; i++) { const o = o0 + (i % RING) * 3; i ? ctx.lineTo(g.pr[o], g.pr[o + 1]) : ctx.moveTo(g.pr[o], g.pr[o + 1]); }
        add(); ctx.strokeStyle = rgba(INK.knock, .22 * pulse * fog); ctx.lineWidth = 9 * g.dep[l]; ctx.stroke();
        over(); ctx.strokeStyle = rgba(INK.knock, .85 * fog); ctx.lineWidth = 1.8 * g.dep[l]; ctx.setLineDash([6, 5]); ctx.stroke(); ctx.setLineDash([]);
        const s = Math.min(g.rr[l] * .28, 14);
        ctx.strokeStyle = rgba(INK.knock, .9 * fog); ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(g.cx[l] - s, g.cy[l] - s); ctx.lineTo(g.cx[l] + s, g.cy[l] + s); ctx.moveTo(g.cx[l] - s, g.cy[l] + s); ctx.lineTo(g.cx[l] + s, g.cy[l] - s); ctx.stroke();
        if (focus < 0 || focus === l) { ctx.font = '700 11px "JB Mono", ui-monospace, monospace'; ctx.fillStyle = rgba(INK.knock, 1); ctx.textAlign = 'center'; ctx.fillText('LAYER ' + (l + 1) + (k === 1 ? ' · ATTENTION OFF' : k === 2 ? ' · MLP OFF' : ' OFF'), g.cx[l], g.cy[l] - g.rr[l] - 5); }
      }
      ctx.fillStyle = 'rgba(255,255,255,.12)';
      for (let i = 0; i < AMB; i++) {
        const o = o0 + Math.floor(i * RING / AMB) * 3, f = .55 + .4 * hash01(l * 97 + i, 3);
        ctx.fillRect(g.cx[l] + (g.pr[o] - g.cx[l]) * f - .8, g.cy[l] + (g.pr[o + 1] - g.cy[l]) * f - .8, 1.6, 1.6);
      }
    }
    // steering: orange waves rolling out of the ring where the push goes in
    steer.forEach((st, i) => {
      const l = Math.max(0, Math.min(L - 1, st.layer));
      for (let q = 0; q < 3; q++) {
        const f = (t * .6 + q / 3 + i * .17) % 1;
        ctx.strokeStyle = rgba(INK.steer, (1 - f) * .55 * Math.min(1, Math.abs(st.strength) + .2)); ctx.lineWidth = 2.4 - 1.6 * f;
        ctx.beginPath(); ctx.arc(g.cx[l], g.cy[l], g.rr[l] * (1 + .45 * f), 0, 7); ctx.stroke();
      }
      if (i === 0) {
        ctx.font = '600 10px "JB Mono", ui-monospace, monospace'; ctx.fillStyle = rgba(INK.steer, 1); ctx.textAlign = 'center';
        const txt = 'steering: ' + steer.map(s => `${s.label} ${s.strength >= 0 ? '+' : '−'}${Math.abs(s.strength).toFixed(1)}`).join('  ');
        ctx.fillText(txt, Math.max(80, Math.min(W - 80, g.cx[l])), Math.max(12, g.cy[l] - g.rr[l] * 1.5));
      }
    });
    // attention heads: diamonds around each full-attention ring
    if (g.H > 0) for (let l = 0; l < L; l++) {
      if (kinds[l] !== 0) continue;
      const fog = fogOf(l), big = l === focus || l === sel;
      for (let h = 0; h < g.H; h++) {
        const x = g.hx[l * g.H + h], y = g.hy[l * g.H + h];
        const off = knockedHeads.has(l + ':' + h) || (kb(l) & 1), s = g.has ? g.hs[l * g.H + h] : .2, chosen = big && h === selHead;
        const col = off ? INK.knock : mixW(INK.attn, s * .6), r = (big ? 4.5 : 2.2) * g.hd[l * g.H + h] * (chosen ? 1.5 : 1), a = ((big ? .55 : .25) + .45 * s) * fog;
        if (!off) { add(); ctx.fillStyle = rgba(col, a * .35 * (.6 + .4 * Math.sin(t * 3 + h))); ctx.beginPath(); ctx.arc(x, y, r * 2.6, 0, 7); ctx.fill(); over(); }
        ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath();
        if (off) { ctx.strokeStyle = rgba(col, a); ctx.lineWidth = 1.4; ctx.stroke(); } else { ctx.fillStyle = rgba(col, a); ctx.fill(); }
        if (chosen) { ctx.strokeStyle = 'rgba(255,255,255,.9)'; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.arc(x, y, r * 1.9, 0, 7); ctx.stroke(); }
        if (big && (g.H <= 24 || h % 2 === 0)) {
          const dx = x - g.cx[l], dy = y - g.cy[l], dl = Math.max(1, Math.hypot(dx, dy));
          ctx.font = '500 9px "JB Mono", ui-monospace, monospace'; ctx.fillStyle = off ? rgba(INK.knock, 1) : '#aab3cc'; ctx.textAlign = 'center';
          ctx.fillText(String(h + 1), x + dx / dl * 12, y + dy / dl * 12 + 3);
        }
      }
    }
    // neurons, with sparks off the strongest
    if (g.has) for (const n of g.n) {
      if (n.s < .06 || (n.j >= 6 && L > 16 && W < 700 && focus < 0)) continue;
      const dead = kb(n.l) & 2, wv = wave(n.l), inten = Math.min(1, (n.s * (.55 + .45 * g.act[n.l]) + wv * .6 * n.s) * (dead ? .25 : 1));
      const base = dead ? INK.dead : n.neg ? INK.neg : kindInk(kinds[n.l]);
      const col = mixW(base, Math.min(.8, .25 + .5 * wv)), r = 1.6 + 3.6 * n.s, tw = .85 + .15 * Math.sin(t * 5 + n.id);
      add();
      if (n.j < 10) { ctx.strokeStyle = rgba(col, .1 + .28 * inten); ctx.lineWidth = .8; ctx.beginPath(); ctx.moveTo(n.sx, n.sy); ctx.lineTo(g.cx[n.l], g.cy[n.l]); ctx.stroke(); }
      ctx.fillStyle = rgba(col, .22 * inten * tw); ctx.beginPath(); ctx.arc(n.sx, n.sy, r * 3.2, 0, 7); ctx.fill();
      if (!dead && n.s > .45 && n.j < 6) {
        const dx = n.sx - g.cx[n.l], dy = n.sy - g.cy[n.l], dl = Math.max(1, Math.hypot(dx, dy)), ux = dx / dl, uy = dy / dl;
        ctx.fillStyle = rgba(mixW(base, .5), .55);
        for (let q = 0; q < (n.s > .75 ? 3 : 2); q++) {
          const f = (t * (.7 + .5 * hash01(n.id, q)) + hash01(n.id * 3 + q, 11)) % 1, jit = (hash01(n.id * 7 + q, 2) - .5) * .9, d = f * 26 * (.6 + n.s);
          ctx.beginPath(); ctx.arc(n.sx + (ux - uy * jit) * d, n.sy + (uy + ux * jit) * d, 1.1, 0, 7); ctx.fill();
        }
      }
      over(); ctx.fillStyle = rgba(col, .55 + .45 * inten); ctx.beginPath(); ctx.arc(n.sx, n.sy, r * .62, 0, 7); ctx.fill();
    }
    // the signal bead for each new word
    if (since < 1.2 && L > 1) {
      const pos = Math.max(0, Math.min(L - 1, head)), l0 = Math.min(L - 2, Math.floor(pos)), fr = pos - l0;
      const x = g.cx[l0] + (g.cx[l0 + 1] - g.cx[l0]) * fr, y = g.cy[l0] + (g.cy[l0 + 1] - g.cy[l0]) * fr, fade = Math.max(0, Math.min(1, 1.2 - since));
      const gr = ctx.createRadialGradient(x, y, 0, x, y, 26);
      gr.addColorStop(0, `rgba(255,255,255,${.9 * fade})`); gr.addColorStop(.45, rgba(INK.gold, .35 * fade)); gr.addColorStop(1, rgba(INK.gold, 0));
      add(); ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(x, y, 26, 0, 7); ctx.fill(); over();
    }
    // labels
    if (L > 1) {
      ctx.font = '500 10px "JB Mono", ui-monospace, monospace'; ctx.fillStyle = '#6f7894'; ctx.textAlign = 'center';
      const lab = (l, s, c) => { if (c) ctx.fillStyle = c; ctx.fillText(s, Math.max(60, Math.min(W - 60, g.cx[l])), Math.min(aH - 4, g.cy[l] + g.rr[l] + 16)); };
      if (focus >= 0 && focus < L) lab(focus, `LAYER ${focus + 1} · ${kinds[focus] === 0 ? (g.H ? g.H + ' heads · tap one' : 'attention') : 'linear attention'} · double-tap to go back`, rgba(kindInk(kinds[focus]), 1));
      else { lab(0, 'LAYER 1'); lab(L - 1, 'LAYER ' + L); }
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
    ctx.font = '500 9px "JB Mono", ui-monospace, monospace'; ctx.fillStyle = '#6f7894';
    ctx.fillText(layers.length === 1 ? `layer ${layers[0] + 1}: where its heads looked` : 'where it looked (all attention layers)', x0 + 12, y0 + 10);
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
      const c1x = fx, c1y = fy - hh, c2x = tx, c2y = ty - hh;
      const gr = ctx.createLinearGradient(fx, 0, tx, 0), a = (.15 + .85 * v) * grow;
      gr.addColorStop(0, rgba(INK.attn, a)); gr.addColorStop(1, rgba(INK.gold, a));
      ctx.strokeStyle = gr;
      ctx.beginPath(); ctx.moveTo(fx, fy); ctx.bezierCurveTo(c1x, c1y, c2x, c2y, tx, ty);
      ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = .25; ctx.lineWidth = (1 + 5 * v) * 2.2; ctx.stroke();
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1; ctx.lineWidth = .8 + 2.4 * v; ctx.stroke();
      // beads flowing toward the new word
      const nb = v > .6 ? 3 : v > .25 ? 2 : 1;
      for (let q = 0; q < nb; q++) {
        const u = (flow * .9 + q / nb + i * .137) % 1, m = 1 - u;
        const bx = m * m * m * fx + 3 * m * m * u * c1x + 3 * m * u * u * c2x + u * u * u * tx, by = m * m * m * fy + 3 * m * m * u * c1y + 3 * m * u * u * c2y + u * u * u * ty;
        ctx.globalCompositeOperation = 'lighter'; ctx.fillStyle = rgba(mix(INK.attn, INK.gold, u), .3 * v * grow); ctx.beginPath(); ctx.arc(bx, by, 3 + 4 * v, 0, 7); ctx.fill();
        ctx.globalCompositeOperation = 'source-over'; ctx.fillStyle = `rgba(255,255,255,${((.4 + .5 * v) * grow).toFixed(3)})`; ctx.beginPath(); ctx.arc(bx, by, 1 + 1.2 * v, 0, 7); ctx.fill();
      }
    }
    for (const [i, cx, ww, lab] of placed) {
      const v = wts[i] / wm, c = mixW([111, 120, 148], v);
      ctx.fillStyle = rgba(c, 1); ctx.fillText(lab, cx - ww / 2, baseY);
    }
    ctx.font = '700 13px Inter, system-ui'; ctx.fillStyle = rgba(INK.gold, 1); ctx.fillText(outS, outX, baseY);
  }

  function pick(px, py) {
    const g = geo, slop = 26, focus = cam.focus;
    if (g.H > 0) {
      let bl = -1, bh = -1, bd = slop * (focus >= 0 ? 1.4 : .8);
      for (let l = 0; l < g.L; l++) if (kinds[l] === 0 && (focus < 0 || l === focus)) for (let h = 0; h < g.H; h++) {
        const d = Math.hypot(g.hx[l * g.H + h] - px, g.hy[l * g.H + h] - py); if (d < bd) { bd = d; bl = l; bh = h; }
      }
      if (bl >= 0) return { layer: bl, head: bh };
    }
    let best = null, bd = slop;
    for (const n of g.n) if (n.s > .15 && (focus < 0 || n.l === focus)) { const d = Math.hypot(n.sx - px, n.sy - py); if (d < bd) { bd = d; best = n; } }
    if (best) return { layer: best.l, slot: best.j };
    let bl = -1, bdl = slop * 1.3;
    for (let l = 0; l < g.L; l++) for (let i = 0; i < RING; i += 2) { const o = (l * RING + i) * 3, d = Math.hypot(g.pr[o] - px, g.pr[o + 1] - py); if (d < bdl) { bdl = d; bl = l; } }
    if (bl < 0 && focus >= 0 && Math.hypot(g.cx[focus] - px, g.cy[focus] - py) < g.rr[focus]) bl = focus;
    return bl >= 0 ? { layer: bl } : null;
  }
  function nearestToCentre() {
    const g = geo; let b = -1, bd = 1e9;
    for (let l = 0; l < g.L; l++) { const d = Math.hypot(g.cx[l] - W / 2, g.cy[l] - (H * .4)); if (d < bd) { bd = d; b = l; } }
    return b;
  }
  const fly = l => { cam.focus = l; cam.touched = 0; };
  const home = () => { cam.focus = -1; cam.touched = 0; };

  function gestures() {
    const pts = new Map(); let start = null, moved = false, holdTimer = 0, held = false, lastTap = 0, lastTapAt = [0, 0];
    const local = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.addEventListener('pointerdown', e => {
      cv.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); moved = false; held = false; start = [e.clientX, e.clientY]; cam.touched = performance.now();
      clearTimeout(holdTimer);
      if (pts.size === 1) holdTimer = setTimeout(() => { if (!moved && pts.size === 1) { held = true; const [x, y] = local(e); onHold(pick(x, y)); if (navigator.vibrate) navigator.vibrate(18); } }, 550);
    });
    cv.addEventListener('pointermove', e => {
      if (!pts.has(e.pointerId)) return;
      const prev = pts.get(e.pointerId), cur = [e.clientX, e.clientY];
      if (start && Math.hypot(cur[0] - start[0], cur[1] - start[1]) > 8) { moved = true; clearTimeout(holdTimer); }
      if (pts.size === 1 && moved) {
        cam.yaw += (cur[0] - prev[0]) / Math.max(1, W) * 3.2;
        cam.pitch = Math.max(-1.3, Math.min(1.3, cam.pitch + (cur[1] - prev[1]) / Math.max(1, H) * 2.4));
      } else if (pts.size === 2) {
        const other = [...pts.entries()].find(([k]) => k !== e.pointerId)[1];
        const d0 = Math.hypot(prev[0] - other[0], prev[1] - other[1]), d1 = Math.hypot(cur[0] - other[0], cur[1] - other[1]);
        if (d0 > 0) {
          const z = d1 / d0; cam.zoom = Math.max(.55, Math.min(4.5, cam.zoom * z));
          if (z > 1 && cam.zoom > 2.1 && cam.focus < 0) cam.focus = nearestToCentre();
          if (z < 1 && cam.zoom < 1.35 && cam.focus >= 0) cam.focus = -1;
        }
        const a0 = Math.atan2(prev[1] - other[1], prev[0] - other[0]), a1 = Math.atan2(cur[1] - other[1], cur[0] - other[0]);
        cam.roll += a1 - a0;
      }
      pts.set(e.pointerId, cur); cam.touched = performance.now();
    });
    const up = e => {
      clearTimeout(holdTimer);
      if (pts.size === 1 && !moved && !held) {
        const [x, y] = local(e), now = performance.now();
        if (now - lastTap < 320 && Math.hypot(x - lastTapAt[0], y - lastTapAt[1]) < 30) {
          const p = pick(x, y), l = p ? p.layer : -1;
          if (cam.focus >= 0 && (l < 0 || l === cam.focus)) home(); else if (l >= 0) fly(l);
          lastTap = 0;
        } else { lastTap = now; lastTapAt = [x, y]; onPick(pick(x, y)); }
      }
      pts.delete(e.pointerId);
    };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', e => { clearTimeout(holdTimer); pts.delete(e.pointerId); });
    cv.addEventListener('contextmenu', e => e.preventDefault());
    cv.addEventListener('gesturestart', e => e.preventDefault()); // Safari: keep pinch on the canvas, not the page
  }

  return {
    setLite(on) { lite = !!on; W = 0; },
    init(canvas, pickCb, holdCb) { cv = canvas; ctx = cv.getContext('2d'); onPick = pickCb || onPick; onHold = holdCb || onHold; build(); gestures(); if (!raf) raf = requestAnimationFrame(draw); },
    setKinds(k, h) { if (h != null && h !== heads) { heads = h; if (!trace) build(); } if (k && k.length && (!trace || trace.L !== k.length)) { kinds = k.slice(); build(); } },
    show(t, fire) { trace = t || null; if (t) kinds = t.kind.slice(); build(); if (fire) pulseAt = performance.now(); },
    select(l, h) { sel = l == null ? -1 : l; selHead = h == null ? -1 : h; },
    /** knocks: [{layer, part (1 attention, 2 MLP, 3 whole), head}] ; steers: [{layer, label, strength}] */
    setKnocks(list) { knocked = new Map(); knockedHeads = new Set(); for (const k of list || []) { if (k.head >= 0) knockedHeads.add(k.layer + ':' + k.head); else knocked.set(k.layer, (knocked.get(k.layer) || 0) | k.part); } },
    setSteer(list) { steer = list || []; },
    setBusy(b) { busy = !!b; },
    fly, home,
    get focus() { return cam.focus; },
    get trace() { return trace; },
    get kinds() { return kinds; },
    word: s => (s || '').replace(/\n/g, '↵').replace(/\t/g, ' ').trim() || (s ? '␣' : ''),
  };
})();
