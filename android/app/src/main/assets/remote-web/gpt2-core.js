/* GPT-2 small, run on the phone itself: byte-level BPE tokenizer and an 8-bit forward pass in plain JavaScript.
 * The weights come from the Fold as one package ("GPT2WQ81"): int8 matrices with one scale per output, float32 for the rest.
 * Shared by the page's worker (gpt2-worker.js) and the desktop check (python/helper_check.mjs). */
(function (root) {
  'use strict';
  const D = 768, NH = 12, HD = 64, L = 12, V = 50257, M = 3072;

  // ---------------------------------------------------------------- tokenizer
  function byteMaps() {
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice(); let n = 0;
    for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    const enc = new Array(256), dec = new Map();
    bs.forEach((b, i) => { const c = String.fromCharCode(cs[i]); enc[b] = c; dec.set(c, b); });
    return { enc, dec };
  }
  const PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class Tokenizer {
    constructor(vocabJson, mergesTxt) {
      this.vocab = typeof vocabJson === 'string' ? JSON.parse(vocabJson) : vocabJson;
      this.inv = []; for (const k in this.vocab) this.inv[this.vocab[k]] = k;
      this.ranks = new Map();
      mergesTxt.split('\n').forEach((line, i) => { if (i === 0 && line.startsWith('#')) return; const t = line.trim(); if (t) this.ranks.set(t, this.ranks.size); });
      const m = byteMaps(); this.benc = m.enc; this.bdec = m.dec;
      this.cache = new Map(); this.te = new TextEncoder();
    }
    bpe(tok) {
      const hit = this.cache.get(tok); if (hit) return hit;
      let w = Array.from(tok);
      while (w.length > 1) {
        let best = -1, bi = -1;
        for (let i = 0; i < w.length - 1; i++) { const r = this.ranks.get(w[i] + ' ' + w[i + 1]); if (r !== undefined && (best < 0 || r < best)) { best = r; bi = i; } }
        if (bi < 0) break;
        const a = w[bi], b = w[bi + 1], nw = [];
        for (let i = 0; i < w.length; i++) { if (i < w.length - 1 && w[i] === a && w[i + 1] === b) { nw.push(a + b); i++; } else nw.push(w[i]); }
        w = nw;
      }
      if (this.cache.size < 20000) this.cache.set(tok, w);
      return w;
    }
    encode(text) {
      const ids = [];
      for (const m of text.matchAll(PAT)) {
        const s = Array.from(this.te.encode(m[0]), b => this.benc[b]).join('');
        for (const p of this.bpe(s)) { const id = this.vocab[p]; if (id !== undefined) ids.push(id); }
      }
      return ids;
    }
    /** Bytes of one token; join them through a streaming TextDecoder to get text. */
    bytes(id) { return Uint8Array.from(Array.from(this.inv[id] || ''), c => this.bdec.get(c) ?? 63); }
    decode(ids) { const td = new TextDecoder(); let s = ''; for (const id of ids) s += td.decode(this.bytes(id), { stream: true }); return s + td.decode(); }
  }

  // ---------------------------------------------------------------- weights
  function loadPackage(buf) {
    const u8 = new Uint8Array(buf);
    const magic = String.fromCharCode(...u8.subarray(0, 8));
    if (magic !== 'GPT2WQ81') throw new Error('Not a GPT-2 helper package');
    const hlen = new DataView(buf).getUint32(8, true);
    const head = JSON.parse(new TextDecoder().decode(u8.subarray(12, 12 + hlen)));
    const base = 12 + hlen;
    if (buf.byteLength < base + head.bytes) throw new Error('The model download was cut short');
    const W = {};
    for (const t of head.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      if (t.q) {
        const ns = t.name === 'wte.weight' ? t.shape[0] : t.shape[1];
        W[t.name] = { q: new Int8Array(buf, base + t.off, n), s: new Float32Array(buf, base + t.soff, ns), shape: t.shape };
      } else W[t.name] = { f: new Float32Array(buf, base + t.off, n), shape: t.shape };
    }
    return W;
  }

  // ---------------------------------------------------------------- model
  class Model {
    constructor(W, ctx = 512) {
      this.W = W; this.ctx = ctx;
      this.layers = [];
      for (let l = 0; l < L; l++) {
        const p = 'h.' + l + '.', g = k => W[p + k];
        this.layers.push({ ln1w: g('ln_1.weight').f, ln1b: g('ln_1.bias').f, qkv: g('attn.c_attn.weight'), qkvb: g('attn.c_attn.bias').f,
          proj: g('attn.c_proj.weight'), projb: g('attn.c_proj.bias').f, ln2w: g('ln_2.weight').f, ln2b: g('ln_2.bias').f,
          fc: g('mlp.c_fc.weight'), fcb: g('mlp.c_fc.bias').f, mp: g('mlp.c_proj.weight'), mpb: g('mlp.c_proj.bias').f,
          K: new Float32Array(ctx * D), Vc: new Float32Array(ctx * D) });
      }
      this.wte = W['wte.weight']; this.wpe = W['wpe.weight'].f; this.lnfw = W['ln_f.weight'].f; this.lnfb = W['ln_f.bias'].f;
      this.x = new Float32Array(D); this.h = new Float32Array(D); this.qkvo = new Float32Array(3 * D); this.att = new Float32Array(D);
      this.tmp = new Float32Array(M); this.sc = new Float32Array(ctx); this.logits = new Float32Array(V); this.pos = 0;
    }
    reset() { this.pos = 0; }
    static ln(x, w, b, out) {
      let mu = 0; for (let i = 0; i < D; i++) mu += x[i]; mu /= D;
      let v = 0; for (let i = 0; i < D; i++) { const d = x[i] - mu; v += d * d; } v /= D;
      const r = 1 / Math.sqrt(v + 1e-5);
      for (let i = 0; i < D; i++) out[i] = (x[i] - mu) * r * w[i] + b[i];
    }
    /** out = x @ W + b for an int8 [in, out] matrix with one scale per output column. */
    static mv(x, nin, Wt, b, out) {
      const nout = Wt.shape[1], q = Wt.q, s = Wt.s;
      out.fill(0, 0, nout);
      for (let i = 0; i < nin; i++) {
        const xi = x[i]; if (xi === 0) continue;
        let r = i * nout;
        for (let o = 0; o < nout; o++, r++) out[o] += xi * q[r];
      }
      for (let o = 0; o < nout; o++) out[o] = out[o] * s[o] + b[o];
    }
    /** Feeds one token; with wantLogits, fills this.logits for the next one. */
    step(tok, wantLogits) {
      const p = this.pos; if (p >= this.ctx) throw new Error('Context full');
      const x = this.x, h = this.h, wq = this.wte.q, ws = this.wte.s[tok];
      for (let i = 0; i < D; i++) x[i] = wq[tok * D + i] * ws + this.wpe[p * D + i];
      const sc = this.sc, att = this.att, qkv = this.qkvo, tmp = this.tmp, inv = 1 / Math.sqrt(HD);
      for (const ly of this.layers) {
        Model.ln(x, ly.ln1w, ly.ln1b, h);
        Model.mv(h, D, ly.qkv, ly.qkvb, qkv);
        ly.K.set(qkv.subarray(D, 2 * D), p * D); ly.Vc.set(qkv.subarray(2 * D, 3 * D), p * D);
        for (let hd = 0; hd < NH; hd++) {
          const o = hd * HD; let mx = -1e30;
          for (let t = 0; t <= p; t++) { let d = 0; const kb = t * D + o; for (let j = 0; j < HD; j++) d += qkv[o + j] * ly.K[kb + j]; d *= inv; sc[t] = d; if (d > mx) mx = d; }
          let sum = 0; for (let t = 0; t <= p; t++) { const e = Math.exp(sc[t] - mx); sc[t] = e; sum += e; }
          for (let j = 0; j < HD; j++) att[o + j] = 0;
          for (let t = 0; t <= p; t++) { const w = sc[t] / sum, vb = t * D + o; for (let j = 0; j < HD; j++) att[o + j] += w * ly.Vc[vb + j]; }
        }
        Model.mv(att, D, ly.proj, ly.projb, h);
        for (let i = 0; i < D; i++) x[i] += h[i];
        Model.ln(x, ly.ln2w, ly.ln2b, h);
        Model.mv(h, D, ly.fc, ly.fcb, tmp);
        for (let i = 0; i < M; i++) { const v = tmp[i]; tmp[i] = .5 * v * (1 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))); }
        Model.mv(tmp, M, ly.mp, ly.mpb, h);
        for (let i = 0; i < D; i++) x[i] += h[i];
      }
      this.pos = p + 1;
      if (!wantLogits) return null;
      Model.ln(x, this.lnfw, this.lnfb, h);
      const lg = this.logits, s = this.wte.s;
      for (let v = 0; v < V; v++) { let d = 0, r = v * D; for (let i = 0; i < D; i++, r++) d += wq[r] * h[i]; lg[v] = d * s[v]; }
      return lg;
    }
  }

  function sample(lg, temperature, rnd = Math.random) {
    let best = 0; for (let v = 1; v < lg.length; v++) if (lg[v] > lg[best]) best = v;
    if (!(temperature > 0.01)) return best;
    const K = 40, top = [];
    for (let v = 0; v < lg.length; v++) {
      if (top.length < K) { top.push(v); if (top.length === K) top.sort((a, b) => lg[b] - lg[a]); continue; }
      if (lg[v] > lg[top[K - 1]]) { let i = K - 1; while (i > 0 && lg[top[i - 1]] < lg[v]) { top[i] = top[i - 1]; i--; } top[i] = v; }
    }
    const mx = lg[top[0]]; let sum = 0; const ps = top.map(v => { const e = Math.exp((lg[v] - mx) / temperature); sum += e; return e; });
    let r = rnd() * sum; for (let i = 0; i < top.length; i++) { r -= ps[i]; if (r <= 0) return top[i]; }
    return top[0];
  }

  /** Writes up to max tokens after prompt; onPiece(text) per token. Yields between tokens so a stop can get in. */
  async function generate(model, tok, prompt, max, temperature, onPiece, stopped) {
    model.reset();
    let ids = tok.encode(prompt);
    if (!ids.length) ids = [50256];
    ids = ids.slice(-Math.max(1, model.ctx - max - 1));
    const t0 = Date.now();
    let lg = null;
    for (let i = 0; i < ids.length; i++) { lg = model.step(ids[i], i === ids.length - 1); if (i % 4 === 3) await new Promise(r => setTimeout(r, 0)); if (stopped()) return 0; }
    const td = new TextDecoder(); let n = 0; const t1 = Date.now();
    for (; n < max && model.pos < model.ctx; n++) {
      const id = sample(lg, temperature);
      if (id === 50256) break;
      const s = td.decode(tok.bytes(id), { stream: true });
      if (s) onPiece(s);
      await new Promise(r => setTimeout(r, 0));
      if (stopped()) break;
      lg = model.step(id, true);
    }
    const tail = td.decode(); if (tail) onPiece(tail);
    return { tokens: n, tps: n / Math.max(.001, (Date.now() - t1) / 1000), prefillMs: t1 - t0 };
  }

  const api = { Tokenizer, Model, loadPackage, sample, generate };
  root.GPT2Core = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof self !== 'undefined' ? self : globalThis);
