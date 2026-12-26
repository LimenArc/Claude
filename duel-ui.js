/* "Attention vs Grassmann" on the iPhone page's Experiments tab: the same two tiny models as the Fold's screen, run here. */
(function () {
  'use strict';
  const INK = { attention: '#a78bff', grassmann: '#ffc46b' }, NAME = { attention: 'Attention', grassmann: 'Grassmann' };
  const KINDS = ['attention', 'grassmann'];
  const show = c => c === ' ' ? '␣' : c === '\n' ? '↵' : c;
  const S = { duel: null, runs: { attention: [], grassmann: [] }, picked: -1, layer: 0, knock: -1, busy: false, prompt: 'Once upon a time, there was a little' };
  const root = $('#duel'); if (!root) return;

  const card = el('button', { class: 'card duel-card', type: 'button' },
    el('div', { class: 't', text: 'Attention vs Grassmann' }),
    el('div', { class: 'd', text: 'Two tiny models, same size, same stories. Compare how they learn, what lights up, and which one you can read.' }),
    el('div', { class: 'go', text: 'Open' }));
  const panel = el('div', { class: 'duel hidden' });
  root.append(card, panel);
  card.addEventListener('click', open);

  async function open() {
    card.classList.add('hidden'); panel.classList.remove('hidden'); document.getElementById('tab-play').classList.add('duel-open'); const sc = document.querySelector('#tab-play .scroll'); if (sc) sc.scrollTop = 0;
    if (S.duel) return render();
    panel.textContent = 'Loading the two models…';
    try {
      const [meta, bin] = await Promise.all([fetch('duel.json').then(r => r.json()), fetch('duel.bin').then(r => r.arrayBuffer())]);
      S.duel = { meta, models: DuelCore.loadAll(bin, meta) };
      render();
    } catch (e) { panel.textContent = "Couldn't load the two models: " + e.message; }
  }
  function close() { panel.classList.add('hidden'); card.classList.remove('hidden'); document.getElementById('tab-play').classList.remove('duel-open'); }

  function sample(p, rnd, temp) {
    const w = Array.from(p, v => Math.pow(Math.max(v, 1e-12), 1 / temp)); let r = rnd() * w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < w.length; i++) { r -= w[i]; if (r <= 0) return i; } return w.length - 1;
  }
  function seeded(s) { return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }   // same dice for both

  async function write() {
    if (S.busy) return; S.busy = true; S.picked = -1;
    for (const k of KINDS) S.runs[k] = [];
    render();
    for (const k of KINDS) {
      const m = S.duel.models[k], rnd = seeded(7), ids = m.encode(S.prompt); m.reset();
      let fed = 0;
      while (ids.length < S.prompt.length + 160) {
        if (m.length >= m.T) { m.reset(); for (let j = fed - m.T / 2 + 1; j < fed; j++) m.step(ids[j], S.knock); }
        const s = m.step(ids[fed], S.knock); S.runs[k].push(s); fed++;
        if (fed >= ids.length) ids.push(sample(s.probs, rnd, .7));
        if (fed % 12 === 0) { renderLetters(); await new Promise(r => setTimeout(r)); }
      }
    }
    S.busy = false; S.picked = S.prompt.length - 1; render();
  }

  function render() {
    const d = S.duel, meta = d.meta; panel.textContent = '';
    const back = el('button', { class: 'btn sm', type: 'button', text: '‹ Experiments' }); back.addEventListener('click', close);
    panel.append(back,
      el('h2', { class: 'h', text: 'Two minds, same size.' }),
      el('p', { class: 'muted lead', text: 'Two tiny models read the same children’s stories one letter at a time, with the same size, steps and settings. Attention mixes letters by looking back with learned weights. Grassmann (the “Attention Is Not What You Need” paper) mixes them through the geometry of pairs of letters a fixed distance apart.' }));
    const scores = el('div', { class: 'duel-scores' }); KINDS.forEach(k => scores.append(score(k))); panel.append(scores);
    const curves = el('div', { class: 'glass' }, el('div', { class: 'card-h', text: 'Learning curves' }), el('div', { class: 'muted sm', text: 'Loss on the text it trains on; lower is better.' }));
    const cv = el('canvas', { class: 'duel-curve' }); curves.append(cv, el('div', { class: 'duel-legend' }, ...KINDS.map(k => el('span', null, el('i', { style: `background:${INK[k]}` }), NAME[k]))), el('p', { class: 'muted sm', text: meta.about }));
    panel.append(curves); drawCurves(cv);

    const wr = el('div', { class: 'glass' }, el('div', { class: 'card-h', text: 'Let them write' }));
    const inp = el('input', { class: 'duel-input', value: S.prompt, maxlength: '100', 'aria-label': 'Start of a story' }); inp.addEventListener('input', () => { S.prompt = inp.value; });
    const go = el('button', { class: 'btn primary', type: 'button', text: S.busy ? 'Writing…' : 'Write' }); go.disabled = S.busy; go.addEventListener('click', write);
    const knocks = el('div', { class: 'duel-chips' });
    const L = d.models.attention.L;
    [-1, ...Array.from({ length: L }, (_, i) => i)].forEach(i => {
      const b = el('button', { class: 'chip' + (S.knock === i ? ' on' : ''), type: 'button', text: i < 0 ? 'Mixing on' : `Switch off layer ${i + 1}` });
      b.addEventListener('click', () => { S.knock = i; render(); }); knocks.append(b);
    });
    wr.append(inp, el('div', { class: 'row' }, go), knocks, el('div', { class: 'muted sm', text: 'Tap any letter to look inside both models at that moment.' }), el('div', { id: 'duelLetters', class: 'duel-two' }));
    panel.append(wr); renderLetters();

    if (S.picked >= 0) {
      const ins = el('div', { class: 'glass' }, el('div', { class: 'card-h', text: `Inside letter ${S.picked + 1}` }));
      const lay = el('div', { class: 'duel-chips' });
      for (let i = 0; i < L; i++) { const b = el('button', { class: 'chip' + (S.layer === i ? ' on' : ''), type: 'button', text: `Layer ${i + 1}` }); b.addEventListener('click', () => { S.layer = i; render(); }); lay.append(b); }
      const two = el('div', { class: 'duel-two' });
      KINDS.forEach(k => { const s = S.runs[k][S.picked]; if (s) two.append(inside(k, s)); });
      ins.append(lay, two); panel.append(ins);
    }
  }

  function score(k) {
    const r = S.duel.meta.report[k], m = S.duel.meta.models[k];
    const lit = r.layers.reduce((a, l) => a + l.active_share, 0) / r.layers.length;
    const stat = (label, v, u) => el('div', { class: 'stat' }, el('div', { class: 'over', text: label }), el('div', { class: 'num', text: v }, u ? el('span', { class: 'u', text: ' ' + u }) : null));
    return el('div', { class: 'glass duel-score', style: `--k:${INK[k]}` },
      el('div', { class: 'card-h' }, el('i', { class: 'dot' }), NAME[k], el('span', { class: 'muted', text: `${m.params.toLocaleString()} numbers` })),
      el('div', { class: 'stats' },
        stat('Bits per letter', r.bits_per_char.toFixed(2)),
        stat('Readable neurons', r.alive_neurons ? Math.round(100 * r.readable_neurons / r.alive_neurons) + '%' : '–', `${r.readable_neurons} of ${r.alive_neurons}`),
        stat('Lit per letter', Math.round(lit * 100) + '%'),
        stat('Train speed', Math.round(m.ms_per_step).toString(), 'ms/step')),
      el('div', { class: 'muted sm', text: `Switching off a layer’s mixing costs ${r.knockout_loss.map(v => (v >= 0 ? '+' : '') + v.toFixed(2)).join(', ')} in loss (layers 1 to ${r.knockout_loss.length}).` }));
  }

  function drawCurves(cv) {
    const dpr = devicePixelRatio || 1, w = cv.clientWidth || 320, h = 160; cv.width = w * dpr; cv.height = h * dpr; cv.style.height = h + 'px';
    const x = cv.getContext('2d'); x.scale(dpr, dpr);
    const pts = KINDS.map(k => S.duel.meta.models[k].curve), all = pts.flat();
    const maxX = Math.max(...all.map(p => p[0]), 1), lo = Math.min(...all.map(p => p[1]));
    const hi = Math.max(...all.filter(p => p[0] > maxX * .03).map(p => p[1]).concat([lo + .1]));
    x.strokeStyle = 'rgba(255,255,255,.09)'; for (let g = 0; g <= 3; g++) { x.beginPath(); x.moveTo(0, h * g / 3); x.lineTo(w, h * g / 3); x.stroke(); }
    KINDS.forEach((k, i) => {
      x.strokeStyle = INK[k]; x.lineWidth = 2; x.beginPath();
      pts[i].forEach(([s, v], j) => { const px = w * s / maxX, py = h * (1 - Math.min(1.05, Math.max(-.05, (v - lo) / (hi - lo)))); j ? x.lineTo(px, py) : x.moveTo(px, py); });
      x.stroke();
    });
  }

  function renderLetters() {
    const box = document.getElementById('duelLetters'); if (!box) return; box.textContent = '';
    KINDS.forEach(k => {
      const col = el('div', { class: 'duel-letters', style: `--k:${INK[k]}` }, el('div', { class: 'nm', text: NAME[k] }));
      const t = el('div', { class: 'txt' });
      S.runs[k].forEach((s, i) => {
        const sp = el('span', { class: (i < S.prompt.length ? 'p' : '') + (i === S.picked ? ' sel' : ''), text: s.char === '\n' ? '↵' : s.char });
        sp.addEventListener('click', () => { S.picked = i; render(); }); t.append(sp);
      });
      col.append(t); box.append(col);
    });
  }

  function bar(frac, color) { return el('div', { class: 'dbar' }, el('i', { style: `width:${Math.max(1, Math.min(100, frac * 100))}%;background:${color}` })); }

  function inside(k, s) {
    const d = S.duel, m = d.models[k], lo = s.layers[S.layer], box = el('div', { class: 'duel-inside', style: `--k:${INK[k]}` }, el('div', { class: 'nm', text: NAME[k] }));
    box.append(el('div', { class: 'over', text: 'Next letter it expects' }));
    Array.from(s.probs).map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5).forEach(([p, i]) =>
      box.append(el('div', { class: 'brow' }, el('code', { text: show(m.vocab[i]) }), bar(p, INK[k]), el('span', { class: 'muted sm', text: Math.round(p * 100) + '%' }))));
    box.append(el('div', { class: 'over', text: 'How it pulled in earlier letters' }));
    const steps = S.runs[k];
    if (lo.attention) {
      box.append(el('div', { class: 'muted sm', text: 'Each color is one of 4 heads; brighter means it looked harder at that letter.' }));
      const cv = el('canvas', { class: 'duel-arcs' }); box.append(cv); requestAnimationFrame(() => arcs(cv, lo.attention, S.picked));
    } else {
      box.append(el('div', { class: 'muted sm', text: `Kept ${Math.round(lo.keep * 100)}% of the letter itself; the rest came from pairs with the letters this far back:` }));
      const mx = Math.max(...lo.offsetPull, 1e-6);
      m.offsets.forEach((o, oi) => { const b = steps[S.picked - o]; box.append(el('div', { class: 'brow o' }, el('code', { text: `${o} back` + (b ? ` (${show(b.char)})` : '') }), bar(lo.offsetPull[oi] / mx, INK.grassmann))); });
    }
    const lit = Array.from(lo.mlp).map((v, n) => [v, n]).filter(([v]) => v > .25).sort((a, b) => b[0] - a[0]);
    box.append(el('div', { class: 'over', text: `Neurons lit in layer ${S.layer + 1}` }), el('div', { class: 'muted sm', text: `${lit.length} of ${lo.mlp.length} lit. Strongest, with what each one tracks across many stories:` }));
    lit.slice(0, 6).forEach(([v, n]) => {
      const lab = d.meta.labels[k][S.layer][n], ok = lab && lab[1] >= .9;
      box.append(el('div', { class: 'brow n' }, el('code', { text: '#' + n }), bar(v / lit[0][0], INK[k]),
        el('span', { class: ok ? 'lab ok' : 'lab', text: !lab ? 'no clear pattern' : ok ? lab[0] : `mostly ${lab[0]} (${Math.round(lab[1] * 100)}%)` })));
    });
    return box;
  }

  function arcs(cv, att, at) {
    const dpr = devicePixelRatio || 1, w = cv.clientWidth || 300, h = 110; cv.width = w * dpr; cv.height = h * dpr; cv.style.height = h + 'px';
    const x = cv.getContext('2d'); x.scale(dpr, dpr);
    const span = Math.min(24, at + 1), first = at - span + 1, cw = w / span, base = h - 10, heads = ['#a78bff', '#3ee0f0', '#ffc46b', '#ff6fae'];
    att.forEach((row, hd) => {
      const shift = row.length - 1 - at;
      for (let j = first; j < at; j++) {
        const wt = row[j + shift]; if (wt === undefined || wt < .04) continue;
        const x0 = cw * (j - first + .5), x1 = cw * (span - .5);
        x.strokeStyle = heads[hd % 4]; x.globalAlpha = Math.min(1, .15 + .85 * wt); x.lineWidth = 1 + 3 * wt;
        x.beginPath(); x.moveTo(x0, base); x.quadraticCurveTo((x0 + x1) / 2, base - (x1 - x0) * .45 - 6 - hd * 4, x1, base); x.stroke();
      }
    });
    x.globalAlpha = 1;
    for (let j = first; j <= at; j++) { x.fillStyle = j === at ? '#e8ebf4' : '#6c748a'; x.beginPath(); x.arc(cw * (j - first + .5), base, j === at ? 3 : 2, 0, 7); x.fill(); }
  }

  if (new URLSearchParams(location.search).get('shot') === 'duel') open().then(write);
})();
