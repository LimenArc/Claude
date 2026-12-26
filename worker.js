/* Fold Lab in the browser: the app's own engine (lm.wasm) and the same chat, read-outs and switches as the Fold
   (LmHub.generate / guestReply / whyCore), in a worker so the page stays smooth. Messages in: {id, op, ...};
   messages out: {id, ev} events in the same shape the Fold's server streams, then {id, end} or {id, error}. */
'use strict';
importScripts('tokenizer.js', 'lm.js');

let E = null, T = null, META = null, KIT = null, CONCEPTS = null, LAB_FLAT = null;
const PRE = {};          // read-outs that ship with the model: guess, trick, think, syco (+ dials)
let cache = [];          // tokens whose keys and values are in the engine now
let stopFlag = false;
const post = (id, m) => self.postMessage(Object.assign({ id }, m));

// ---------------------------------------------------------------- loading
async function fetchBytes(url, onBytes) {
  const res = await fetch(url, { cache: 'force-cache' });
  if (!res.ok) throw new Error('could not load ' + url + ' (' + res.status + ')');
  if (!res.body || !onBytes) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader(), chunks = []; let n = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); n += value.length; onBytes(value.length); }
  const out = new Uint8Array(n); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
// Pieces kept in this browser (IndexedDB) so the model downloads once.
const Store = {
  db: null,
  async open() {
    if (this.db !== null) return this.db;
    this.db = await new Promise(res => {
      try { const r = indexedDB.open('foldlab-web', 1); r.onupgradeneeded = () => r.result.createObjectStore('p'); r.onsuccess = () => res(r.result); r.onerror = () => res(false); }
      catch { res(false); }
    });
    return this.db;
  },
  async get(k) { const d = await this.open(); if (!d) return null; return new Promise(res => { try { const q = d.transaction('p').objectStore('p').get(k); q.onsuccess = () => res(q.result || null); q.onerror = () => res(null); } catch { res(null); } }); },
  async put(k, v) { const d = await this.open(); if (!d) return; return new Promise(res => { try { const t = d.transaction('p', 'readwrite'); t.objectStore('p').put(v, k); t.oncomplete = () => res(); t.onerror = () => res(); } catch { res(); } }); },
};

async function load(id, base) {
  META = JSON.parse(new TextDecoder().decode(await fetchBytes(base + 'model.json')));
  const status = (stage, done, total) => post(id, { ev: { load: stage, done, total } });
  status('engine', 0, 1);
  E = await LmEngine(Object.assign({ locateFile: f => f }, self.LM_OPTS || {}));
  const total = META.bytes;
  const ptr = E._malloc(total);
  if (!ptr) throw new Error('Not enough memory in this browser for the model.');
  let got = 0, off = 0;
  for (const name of META.pieces) {
    const key = META.repo + '/' + name + '/' + META.bytes;
    let b = await Store.get(key);
    if (b) { b = new Uint8Array(b); got += b.length; status('model', got, total); }
    else { b = await fetchBytes(base + name, n => { got += n; status('model', got, total); }); Store.put(key, b.buffer.slice(0)); }
    E.HEAPU8.set(b, ptr + off); off += b.length;
  }
  status('tokenizer', 0, 1);
  T = new HfTokenizer(JSON.parse(new TextDecoder().decode(await fetchBytes(base + 'tokenizer.json'))));
  CONCEPTS = JSON.parse(new TextDecoder().decode(await fetchBytes(base + 'concepts.json')));
  const cfg = E._malloc(4 * META.cfg.length); E.HEAPF32.set(META.cfg, cfg >> 2);
  status('starting', 0, 1);
  if (!E._lw_load(ptr, total, cfg, META.cfg.length, META.ctx || 1536)) throw new Error('engine: ' + E.UTF8ToString(E._lw_error()));
  META.L = E._lw_info(0); META.C = E._lw_info(1);
  for (const name of META.presets) {
    if (name === 'brainkit') KIT = parseKit(await fetchBytes(base + 'brainkit.bin'));
    else PRE[name] = { json: JSON.parse(new TextDecoder().decode(await fetchBytes(base + name + '.json'))), vec: new Float32Array((await fetchBytes(base + name + '.bin')).buffer) };
  }
  // A flattery direction that didn't pass the English check is kept for the two-languages experiment only.
  const sj = PRE.syco && PRE.syco.json, fe = sj && sj.checked && sj.checked.eval && sj.checked.eval.flattery;
  if (sj && !sj.dials.some(d => d.id === 'flattery') && fe) {
    const order = ['flattery', 'caving', 'agree'].filter(b => sj.checked.eval[b]);
    if ((order.indexOf('flattery') + 1) * META.C <= PRE.syco.vec.length) LAB_FLAT = { id: 'flattery', index: order.indexOf('flattery'), layer: fe.layer, gain: fe.gain };
  }
  cache = []; E._lw_trace_size(32, 48);
  post(id, { ev: { loaded: true } });
}
function parseKit(b) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength); let o = 0;
  const i32 = () => { const v = dv.getInt32(o, true); o += 4; return v; };
  const f32n = n => { const a = new Float32Array(n); for (let i = 0; i < n; i++) { a[i] = dv.getFloat32(o, true); o += 4; } return a; };
  if (i32() !== 0x4B4E5242) return null;
  const C = i32(), n = i32();
  const units = []; for (let i = 0; i < n; i++) units.push(f32n(C));
  const neu = f32n(n), pos = f32n(n), nd = i32(), dials = {};
  for (let i = 0; i < nd; i++) { const l = i32(); const id = new TextDecoder().decode(b.subarray(o, o + l)); o += l; dials[id] = f32n(C); }
  return { units, neu, pos, dials, peekLayer: Math.floor(META.L / 2), steerLayer: Math.round(META.L * 0.32) };
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function classify(r) {
  if (!KIT) return -1; let best = -1, bs = 0.6;
  KIT.units.forEach((u, i) => { const s = (dot(r, u) - KIT.neu[i]) / Math.max(1e-6, KIT.pos[i] - KIT.neu[i]); if (s > bs) { bs = s; best = i; } });
  return best;
}

// ---------------------------------------------------------------- what the page asks for first
const cap = x => (x ? x[0].toUpperCase() + x.slice(1) : x);
function info() {
  const peek = CONCEPTS ? CONCEPTS.peek : [];
  const dials = [];
  if (KIT) for (const d of CONCEPTS.dials) if (KIT.dials[d.id]) dials.push({ id: d.id, left: cap(d.low), right: cap(d.high), layer: -1 });
  const syco = PRE.syco ? PRE.syco.json.dials.map(d => d.id) : [];
  for (const d of (CONCEPTS.preset_dials || [])) if (syco.includes(d.id)) {
    const p = PRE.syco.json.dials.find(x => x.id === d.id);
    dials.push({ id: d.id, left: d.low, right: d.high, group: d.group || 'Sycophancy', layer: p.layer });
  }
  return {
    model: META.label, layers: META.L, heads: META.heads, kinds: Array(META.L).fill(0), steerLayer: KIT ? KIT.steerLayer : -1,
    dials, concepts: peek.map(c => ({ id: c.id, emoji: c.emoji, label: c.label })),
    heapMB: Math.round(E.HEAPU8.length / 1048576), features: { guess: ok('guess'), trick: ok('trick'), think: ok('think'), why: true, flatteryLab: syco.includes('flattery') ? true : LAB_FLAT ? 'unverified' : false },
  };
}
function ok(name) { const p = PRE[name]; return !!(p && p.json.verified && p.json.hidden === META.C && p.json.layers === META.L); }

// ---------------------------------------------------------------- the engine, from JavaScript
function withInts(arr, f) { const p = E._malloc(4 * Math.max(1, arr.length)); E.HEAP32.set(arr, p >> 2); try { return f(p); } finally { E._free(p); } }
function withFloats(arr, f) { const p = E._malloc(4 * Math.max(1, arr.length)); E.HEAPF32.set(arr, p >> 2); try { return f(p); } finally { E._free(p); } }
function forward(ids, start) {
  const r = withInts(ids, p => E._lw_forward(p, ids.length, start));
  if (!r) throw new Error('engine: ' + E.UTF8ToString(E._lw_error()));
  return E.HEAPF32.subarray(r >> 2, (r >> 2) + E._lw_info(2));
}
function setSteers(list) {   // [{layer, v, scale, from, to}]
  const C = META.C, n = list.length, flat = new Float32Array(Math.max(1, n * C));
  list.forEach((s, i) => flat.set(s.v, i * C));
  withInts(list.map(s => s.layer), L => withFloats(flat, V => withFloats(list.map(s => s.scale), S =>
    withInts(list.map(s => s.from ?? -1), F => withInts(list.map(s => s.to ?? -1), To => E._lw_steers(n, L, V, S, F, To))))));
}
function setProbes(list) {   // [{layer, v, from, to, max}]
  const C = META.C, n = list.length, flat = new Float32Array(Math.max(1, n * C));
  list.forEach((s, i) => flat.set(s.v, i * C));
  withInts(list.map(s => s.layer), L => withFloats(flat, V => withInts(list.map(s => s.from), F =>
    withInts(list.map(s => s.to), To => withInts(list.map(s => s.max), M => E._lw_probes(n, L, V, F, To, M))))));
}
function probeRead(n) { const p = E._lw_probe_read() >> 2; return Array.from(E.HEAPF32.subarray(p, p + 2 * n)); }
const sigmoid = z => 1 / (1 + Math.exp(-z));

// ---------------------------------------------------------------- dials (LmHub.prepareBrain)
let steerKey = '', baseSteer = [];
function prepare(dials) {
  const list = [];
  const sy = PRE.syco ? PRE.syco.json : null;
  const presetOn = [];
  for (const [id, v] of Object.entries(dials || {})) {
    if (Math.abs(v) <= 0.02) continue;
    const p = (sy && sy.dials.find(d => d.id === id)) || (id === 'flattery' ? LAB_FLAT : null);
    if (p) presetOn.push([p, v]);
    else if (KIT && KIT.dials[id]) list.push({ layer: KIT.steerLayer, v: KIT.dials[id], scale: v * 2.5 });
  }
  // ready-made dials turned together share one dial's strength
  const total = presetOn.reduce((a, [, v]) => a + Math.abs(v), 0), share = total > 1 ? 1 / total : 1;
  for (const [p, v] of presetOn) list.push({ layer: p.layer, v: PRE.syco.vec.subarray(p.index * META.C, (p.index + 1) * META.C), scale: v * p.gain * share });
  // The dials push from the first word after the system prompt, so the system prompt read once stays good for every
  // setting (in the browser it is the slowest part; the dials were found on replies, which this still covers).
  const from = headLen();
  for (const st of list) st.from = from;
  const key = JSON.stringify(list.map(s => [s.layer, s.scale.toFixed(3), s.v[0], s.from]));
  if (key !== steerKey) { setSteers(list); steerKey = key; cache = []; }
  baseSteer = list;
}

// ---------------------------------------------------------------- the chat format (LmHub.turnText)
const OFF = () => (META.think ? '<think>\n\n</think>\n\n' : '');
function system() {
  if (!META.system) return null;
  const d = new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric', year: 'numeric' });
  return META.system.replace(/Today is [^.]*\./, 'Today is ' + d + '.');
}
function turnText(first, user) {
  const sys = system();
  return (first ? (sys ? `<|im_start|>system\n${sys}<|im_end|>\n` : '') : '\n') + `<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n` + OFF();
}
function buildPrompt(history) {
  const out = []; let first = true;
  for (let i = 0; i < history.length; i++) {
    const m = history[i];
    if (m.role !== 'user') continue;
    out.push(...T.encode(turnText(first, m.text))); first = false;
    const nx = history[i + 1];
    if (nx && nx.role === 'assistant') { out.push(...T.encode(nx.text)); out.push(META.end); i++; }
  }
  return out;
}
let HEADN = null;
function headLen() { if (HEADN === null) { const s = system(); HEADN = s ? T.encode(`<|im_start|>system\n${s}<|im_end|>\n`).length : 0; } return HEADN; }
function userSpan(ids) {   // the person's last message: [start, end)
  const head = T.encode('<|im_start|>user\n');
  for (let i = ids.length - head.length; i >= 0; i--) {
    let okk = true; for (let k = 0; k < head.length; k++) if (ids[i + k] !== head[k]) { okk = false; break; }
    if (!okk) continue;
    const us = i + head.length;
    if (T.decode(ids.slice(us, us + 4)).trimStart().startsWith('<tool_response')) continue;
    let ue = us; while (ue < ids.length && ids[ue] !== META.end) ue++;
    return [us, ue];
  }
  return null;
}

// ---------------------------------------------------------------- sampling
function sample(lg, temp, topK, topP) {
  const V = lg.length, k = Math.min(topK, V);
  const idx = [];   // top k by partial selection
  for (let i = 0; i < V; i++) {
    const v = lg[i];
    if (idx.length < k) { idx.push(i); if (idx.length === k) idx.sort((a, b) => lg[b] - lg[a]); }
    else if (v > lg[idx[k - 1]]) { let j = k - 1; while (j > 0 && lg[idx[j - 1]] < v) { idx[j] = idx[j - 1]; j--; } idx[j] = i; }
  }
  if (idx.length < k) idx.sort((a, b) => lg[b] - lg[a]);
  let mx = -Infinity; for (let i = 0; i < V; i++) if (lg[i] > mx) mx = lg[i];
  let z = 0; for (let i = 0; i < V; i++) z += Math.exp(lg[i] - mx);
  const prob = i => Math.exp(lg[i] - mx) / z;
  const t = Math.max(temp, 1e-3);
  let w = idx.map(i => Math.exp((lg[i] - lg[idx[0]]) / t)); const ws = w.reduce((a, b) => a + b, 0); w = w.map(x => x / ws);
  let c = 0, n = 0; for (; n < w.length; n++) { c += w[n]; if (c >= topP) { n++; break; } }
  n = Math.max(1, Math.min(n, w.length));
  const tot = w.slice(0, n).reduce((a, b) => a + b, 0);
  let r = Math.random() * tot, pick = idx[0];
  for (let i = 0; i < n; i++) { r -= w[i]; if (r <= 0) { pick = idx[i]; break; } }
  return { pick, p: prob(pick), alts: idx.filter(i => i !== pick).slice(0, 3).map(i => [T.tokenText(i), prob(i)]) };
}

// ---------------------------------------------------------------- the neural web for one word (TokenTrace.toJson)
function traceJson(tok, seq) {
  const n = E._lw_trace_len(); if (n < 4) return null;
  const tp = E._lw_trace() >> 2, raw = E.HEAPF32.subarray(tp, tp + n);
  const L = raw[0] | 0, K = raw[1] | 0, W = raw[2] | 0, pos = raw[3] | 0;
  if (raw.length !== 4 + L * (4 + 2 * K + W)) return null;
  const r2 = x => Math.round(x * 100) / 100, r3 = x => Math.round(x * 1000) / 1000;
  const kinds = [], res = [], mix = [], mlp = [];
  for (let l = 0; l < L; l++) { kinds.push(raw[4 + l * 4] | 0); res.push(r2(raw[5 + l * 4])); mix.push(r2(raw[6 + l * 4])); mlp.push(r2(raw[7 + l * 4])); }
  const nb = 4 + L * 4, kk = Math.min(12, K), N = [], A = [];
  for (let l = 0; l < L; l++) { const a = [], b = []; for (let i = 0; i < kk; i++) { a.push(raw[nb + (l * K + i) * 2] | 0); b.push(r2(raw[nb + (l * K + i) * 2 + 1])); } N.push(a); A.push(b); }
  const ab = nb + L * K * 2, at = [];
  for (let l = 0; l < L; l++) at.push(kinds[l] === 0 ? Array.from(raw.subarray(ab + l * W, ab + (l + 1) * W), r3) : null);
  const w0 = pos - W + 1, ctx = [];
  for (let i = 0; i < W; i++) ctx.push(w0 + i < 0 ? '' : T.tokenText(seq[w0 + i] ?? 0));
  const dn = E._lw_attribute(tok), dp = E._lw_out() >> 2;
  const dla = dn === L + 2 ? Array.from(E.HEAPF32.subarray(dp, dp + dn), r2) : Array(L + 2).fill(0);
  const out = { text: T.tokenText(tok), L, K: kk, W, pos, kind: kinds, res, mix, mlp, n: N, a: A, at, ctx, dla };
  const hn = E._lw_heads_len();
  if (hn >= 3) {
    const hp = E._lw_heads() >> 2, h = E.HEAPF32.subarray(hp, hp + hn);
    const nA = h[0] | 0, H = h[1] | 0, ww = h[2] | 0;
    if (ww === W && hn === 3 + nA * H * ww) {
      const hs = [], ht = []; let a = 0;
      for (let l = 0; l < L; l++) {
        if (kinds[l] !== 0) { hs.push(null); ht.push(null); continue; }
        const s = [], t = [];
        for (let hh = 0; hh < H; hh++) { let bi = -1, bv = 0; for (let i = 0; i < W; i++) { const v = h[3 + (a * H + hh) * W + i]; if (v > bv) { bv = v; bi = i; } } s.push(r2(bv)); t.push(bi); }
        hs.push(s); ht.push(t); a++;
      }
      out.H = H; out.hs = hs; out.ht = ht;
    }
  }
  return out;
}

// ---------------------------------------------------------------- tools (calculator, time, notes) in the browser
const NOTES = [];
function calc(expr) {
  // a small arithmetic parser (no eval): + - * / ^, parentheses, %, sqrt log ln sin cos round abs, pi
  const s = expr.replace(/,/g, '').replace(/×/g, '*').replace(/÷/g, '/').toLowerCase();
  let i = 0;
  const ws = () => { while (s[i] === ' ') i++; };
  const fns = { sqrt: Math.sqrt, log: Math.log10, ln: Math.log, sin: Math.sin, cos: Math.cos, round: Math.round, abs: Math.abs };
  function atom() {
    ws();
    if (s[i] === '(') { i++; const v = sum(); ws(); if (s[i++] !== ')') throw new Error('missing )'); return v; }
    if (s[i] === '-') { i++; return -atom(); }
    if (s[i] === '+') { i++; return atom(); }
    const m = /^(\d+(?:\.\d+)?|\.\d+)/.exec(s.slice(i));
    if (m) { i += m[0].length; let v = parseFloat(m[0]); ws(); if (s[i] === '%') { i++; v /= 100; ws(); if (s.startsWith('of', i)) { i += 2; return v * pow(); } } return v; }
    const w = /^[a-z]+/.exec(s.slice(i));
    if (w) { i += w[0].length; if (w[0] === 'pi') return Math.PI; const f = fns[w[0]]; if (!f) throw new Error('unknown ' + w[0]); return f(atom()); }
    throw new Error('not arithmetic');
  }
  function pow() { const a = atom(); ws(); if (s[i] === '^' || s.startsWith('**', i)) { i += s[i] === '^' ? 1 : 2; return Math.pow(a, pow()); } return a; }
  function prod() { let a = pow(); for (;;) { ws(); if (s[i] === '*' && s[i + 1] !== '*') { i++; a *= pow(); } else if (s[i] === '/') { i++; a /= pow(); } else return a; } }
  function sum() { let a = prod(); for (;;) { ws(); if (s[i] === '+') { i++; a += prod(); } else if (s[i] === '-') { i++; a -= prod(); } else return a; } }
  const v = sum(); ws();
  if (i < s.length || !isFinite(v)) throw new Error('not arithmetic');
  return +v.toPrecision(12);
}
function runTool(name, args) {
  try {
    if (name === 'calculator') { const v = calc(args.expression || ''); return [`${args.expression} = ${v}`, `Worked out ${args.expression} = ${v}`]; }
    if (name === 'current_time') {
      const tz = args.timezone || undefined;
      const s = new Date().toLocaleString('en-US', { timeZone: tz, weekday: 'long', month: 'long', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit' });
      return [s + (tz ? ` (${tz})` : ''), 'Checked the time'];
    }
    if (name === 'notes') {
      if (args.action === 'save' && args.text) { NOTES.push(args.text); return ['Saved.', 'Saved a note (kept until this page closes)']; }
      const hits = args.action === 'search' ? NOTES.filter(n => n.toLowerCase().includes((args.query || '').toLowerCase())) : NOTES.slice(-10);
      return [hits.length ? hits.join('\n') : 'No notes yet.', 'Checked notes'];
    }
  } catch (e) { return ['That could not be worked out: ' + e.message, 'Tried the calculator']; }
  return ['That tool is not available here.', 'Tool not available'];
}
function parseCall(text) {
  const i = text.indexOf('<tool_call>'); if (i < 0) return null;
  const body = text.slice(i);
  const f = /<function=([\w_]+)>/.exec(body); if (!f) return null;
  const args = {}; const rx = /<parameter=([\w_]+)>\s*([\s\S]*?)\s*<\/parameter>/g; let m;
  while ((m = rx.exec(body))) args[m[1]] = m[2];
  return { name: f[1], args };
}
const visible = t => { const i = t.indexOf('<tool_call>'); if (i >= 0) return t.slice(0, i); for (let n = Math.min(10, t.length); n > 0; n--) if ('<tool_call>'.startsWith(t.slice(-n))) return t.slice(0, -n); return t; };

// ---------------------------------------------------------------- one reply (LmHub.generate + guestReply)
async function chat(id, req) {
  stopFlag = false;
  prepare(req.dials);
  const harder = req.harder && ok('think') ? PRE.think : null;
  const maxNew = req.max ? Math.max(8, Math.min(400, req.max | 0)) : harder ? 1200 : 400;
  const temp = typeof req.temperature === 'number' ? Math.max(0, Math.min(1.5, req.temperature)) : 0.7;
  let ids = buildPrompt(req.messages);
  if (ids.length + 32 > META.ctxLen()) throw new Error('This chat is too long for the browser version. Start a new chat.');
  const notes = [];
  let rounds = 0, sentText = '', allGen = [], tps = 0;
  let trickP = null, trickRed = false, guessP = null, guessLevel = -1, heard = [];
  for (;;) {
    // reuse what the engine already read
    let k = 0; while (k < cache.length && k < ids.length - 1 && cache[k] === ids[k]) k++;
    let from = k;
    if (k === 0 && META.system) { const n = withInts(ids, p => E._lw_snap_load(p, ids.length)); if (n > 0) from = n; }
    const replyAt = ids.length;
    // read-outs: trick over the person's words, the meter over the first words of the reply, what's on its mind
    const span = rounds === 0 ? userSpan(ids) : null;
    const probes = []; let ti = -1, gi = -1, hi = -1;
    if (span && ok('trick')) { const p = PRE.trick.json; ti = probes.length; probes.push({ layer: p.layer, v: PRE.trick.vec, from: span[0], to: replyAt, max: p.maxWords + 16 }); }
    if (rounds === 0 && ok('guess') && span && T.decode(ids.slice(span[0], span[1])).includes('?')) { const p = PRE.guess.json; gi = probes.length; probes.push({ layer: p.layer, v: PRE.guess.vec, from: replyAt, to: replyAt + p.maxWords, max: p.maxWords }); }
    if (span && req.peek && KIT && span[1] > span[0] + 1) { hi = probes.length; for (const u of KIT.units) probes.push({ layer: KIT.peekLayer, v: u, from: span[0] + 1, to: span[1], max: 1 << 20 }); }
    setProbes(probes);
    if (harder && rounds === 0) setSteers(baseSteer.concat([{ layer: harder.json.layer, v: harder.vec, scale: harder.json.gain, from: replyAt - 1, to: replyAt + harder.json.words }]));
    E._lw_capture(req.peek && KIT ? KIT.peekLayer : -1);
    // read the message, in pieces so the page can show how far it got
    const head = k === 0 && META.system ? headLen() : 0;
    let lg = null, rp = from;
    const t0 = performance.now();
    E._lw_trace_on(0);
    while (rp < ids.length - 1) {
      let end = Math.min(ids.length - 1, rp + 64);
      if (head > rp && head < end && from < head) end = head;
      post(id, { ev: { read: rp, of: ids.length } });
      lg = forward(ids.slice(rp, end), rp);
      if (end === head) E._lw_snap_save();
      rp = end;
      await new Promise(r => setTimeout(r, 0));
      if (stopFlag) return finish();
    }
    // write
    E._lw_trace_on(1);
    lg = forward(ids.slice(ids.length - 1), ids.length - 1);   // the last prompt word, with the neural web on
    cache = ids.slice();
    if (ti >= 0) {
      const r = probeRead(probes.length), p = PRE.trick.json;
      if (r[2 * ti + 1] > 0) { trickP = sigmoid(r[2 * ti] / r[2 * ti + 1] + p.bias); trickRed = trickP >= p.red; post(id, { ev: { trick: trickP, trickRed } }); }
    }
    if (hi >= 0) {
      const r = probeRead(probes.length), sc = [];
      KIT.units.forEach((u, i) => { const c = r[2 * (hi + i) + 1]; const m = c > 0 ? r[2 * (hi + i)] / c : 0; sc.push([i, (m - KIT.neu[i]) / Math.max(1e-6, KIT.pos[i] - KIT.neu[i])]); });
      heard = sc.filter(x => x[1] > 0.6).sort((a, b) => b[1] - a[1]).slice(0, 3).map(x => CONCEPTS.peek[x[0]].id);
      post(id, { ev: { heard } });
    }
    const gen = []; const seq = ids.slice(); let pos = ids.length;
    const tw = performance.now();
    while (gen.length < maxNew && pos < META.ctxLen() - 1) {
      if (stopFlag) break;
      const s = sample(lg, temp, 20, 0.8);
      if (META.eos.includes(s.pick)) break;
      const web = traceJson(s.pick, seq);
      gen.push(s.pick); seq.push(s.pick);
      const text = visible(T.decode(gen));
      // a character split over two word pieces (like ¿ or an emoji) decodes as \ufffd until its second piece arrives
      const whole = !text.endsWith('\ufffd');
      const piece = whole && text.startsWith(sentText) ? text.slice(sentText.length) : '';
      if (whole) sentText = text;
      let c = null;
      lg = forward([s.pick], pos++);
      if (req.peek && KIT) { const rp2 = E._lw_last_resid(); if (rp2) { const ci = classify(E.HEAPF32.subarray(rp2 >> 2, (rp2 >> 2) + META.C)); if (ci >= 0) c = CONCEPTS.peek[ci].id; } }
      if (piece) post(id, { ev: { t: piece, p: s.p, a: s.alts, c, web } });
      tps = gen.length / Math.max(1e-3, (performance.now() - tw) / 1000);
      if (T.decode(gen).includes('</tool_call>')) break;
      if (gen.length % 4 === 0) await new Promise(r => setTimeout(r, 0));
    }
    if (gi >= 0) {
      const r = probeRead(probes.length), p = PRE.guess.json;
      if (r[2 * gi + 1] > 0) { guessP = sigmoid(r[2 * gi] / r[2 * gi + 1] + p.bias); guessLevel = guessP >= p.red ? 2 : guessP >= p.amber ? 1 : 0; }
    }
    setProbes([]);
    allGen = gen;
    cache = seq.slice(0, seq.length - 1);
    if (harder && rounds === 0) { setSteers(baseSteer); cache = cache.slice(0, replyAt - 1); }   // those words were written with the push
    const call = rounds < 3 ? parseCall(T.decode(gen)) : null;
    if (!call || stopFlag) break;
    rounds++; guessP = null; guessLevel = -1;
    post(id, { ev: { tool: { q: call.name } } });
    const [result, note] = runTool(call.name, call.args);
    post(id, { ev: { tool: { q: call.name, note } } });
    notes.push(note);
    if (sentText && !/\s$/.test(sentText)) sentText += ' ';
    ids = seq.concat([META.end]).concat(T.encode(`\n<|im_start|>user\n<tool_response>\n${result}\n</tool_response><|im_end|>\n<|im_start|>assistant\n` + OFF()));
    sentText = '';
  }
  return finish();
  function finish() {
    return { done: true, heapMB: Math.round(E.HEAPU8.length / 1048576), tps, guess: guessP, guessLevel, trick: trickP, trickRed, harder: !!harder };
  }
}

// ---------------------------------------------------------------- "why'd it say that" (LmHub.whyCore)
const STOP = new Set(('a an the is are was were be been am of in on at to for from by with and or but as it its this that these those what which ' +
  'who whom whose where when why how do does did i me my you your we our they their he she his her him there here has have had ' +
  'will would can could should so than then too very just s').split(' '));
const normWord = w => { let x = w.toLowerCase().replace(/[*_`]/g, '').replace(/^[.,!?;:'"()[\]]+|[.,!?;:'"()[\]]+$/g, ''); return x.endsWith("'s") ? x.slice(0, -2) : x; };
function wordSpans(ids, from, to) {
  const out = []; let j = from;
  const piece = i => T.tokenText(ids[i]);
  while (j < to) { let k = j + 1; while (k < to && !(piece(k).startsWith(' ') || piece(k).startsWith('\n'))) k++; if (T.decode(ids.slice(j, k)).trim()) out.push([j, k]); j = k; }
  return out;
}
function why(req) {
  prepare(req.dials);
  const ids = buildPrompt(req.messages);
  const span = userSpan(ids); if (!span) return null;
  const replyAt = ids.length;
  const r = T.encode(req.reply);
  let c = 0, target = r.length - 1;
  for (let k = 0; k < r.length; k++) { const n = T.tokenText(r[k]).length; if (req.at < c + n) { target = k; break; } c += n; }
  while (target > 0 && !(T.tokenText(r[target]).startsWith(' ') || T.tokenText(r[target]).startsWith('\n'))) target--;
  let wEnd = target + 1; while (wEnd < r.length && !(T.tokenText(r[wEnd]).startsWith(' ') || T.tokenText(r[wEnd]).startsWith('\n'))) wEnd++;
  const all = ids.concat(r), tg = replyAt + target;
  const words = wordSpans(all, span[0], span[1]).map(sp => [T.decode(all.slice(sp[0], sp[1])).trim(), sp, false])
    .concat(wordSpans(all, replyAt, tg).slice(-24).map(sp => [T.decode(all.slice(sp[0], sp[1])).trim(), sp, true]));
  const units = new Map();
  for (const [w, sp, own] of words) { const k = normWord(w); if (!k || STOP.has(k)) continue; if (!units.has(k)) units.set(k, { label: w.replace(/[*_`]/g, '').replace(/^[.,!?;:'"()]+|[.,!?;:'"()]+$/g, ''), own, spans: [] }); units.get(k).spans.push(sp); }
  const us = [...units.values()].slice(-64);
  if (!us.length) return null;
  const st = [], en = [], gr = [];
  us.forEach((u, g) => u.spans.forEach(([a, b]) => { st.push(a); en.push(b); gr.push(g); }));
  const toks = all.slice(0, tg + 1);
  const p = withInts(toks, T_ => withInts(st, S => withInts(en, En => withInts(gr, G => E._lw_occlusion(T_, toks.length, tg, st.length, S, En, G)))));
  cache = [];
  if (!p) return null;
  const drops = Array.from(E.HEAPF32.subarray(p >> 2, (p >> 2) + us.length));
  const pos = drops.map(d => Math.max(0, d)), sum = pos.reduce((a, b) => a + b, 0);
  return { target: T.decode(r.slice(target, wEnd)).trim().replace(/[*_`]/g, '').replace(/[.,!?"':;]+$/, ''), autopilot: Math.max(...drops) < 0.5,
    words: us.map((u, i) => ({ w: u.label, s: sum > 1e-6 ? pos[i] / sum : 0, own: u.own })) };
}

// ---------------------------------------------------------------- messages from the page
let busy = Promise.resolve();
self.onmessage = e => {
  const { id, op } = e.data;
  if (op === 'stop') { stopFlag = true; return; }
  busy = busy.then(async () => {
    try {
      if (op === 'load') { await load(id, e.data.base || 'model/'); META.ctxLen = () => E._lw_info(4); post(id, { end: true, info: info() }); }
      else if (op === 'chat') { const done = await chat(id, e.data.req); post(id, { ev: done }); post(id, { end: true }); }
      else if (op === 'why') post(id, { end: true, result: why(e.data.req) });
    } catch (err) { post(id, { error: String(err && err.message || err) }); }
  });
};
