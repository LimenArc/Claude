/* The two tiny duel models (attention vs Grassmann, python/duel/train.py), run on the iPhone page in plain JavaScript.
 * Same math as DuelModel.kt; python/duel/check_js.mjs checks both against the training script's outputs. */
(function (root) {
  'use strict';
  function half(h) {
    const s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const v = e === 0 ? m / 1024 * 6.103515625e-5 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * Math.pow(2, e - 15);
    return s ? -v : v;
  }
  function erf(x) {
    const t = 1 / (1 + 0.3275911 * Math.abs(x));
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return x >= 0 ? y : -y;
  }
  function softmax(x) { let mx = -Infinity; for (const v of x) if (v > mx) mx = v; let s = 0; for (let i = 0; i < x.length; i++) { x[i] = Math.exp(x[i] - mx); s += x[i]; } for (let i = 0; i < x.length; i++) x[i] /= s; return x; }

  function loadAll(buf, meta) {
    const u8 = new Uint8Array(buf), dv = new DataView(buf);
    if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== 'DUEL') throw new Error('not a duel file');
    const hl = dv.getUint32(4, true);
    const idx = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + hl)));
    const base = 8 + hl, W = {};
    for (const e of idx) {
      const n = e.shape.reduce((a, b) => a * b, 1), a = new Float32Array(n), o = base + e.offset;
      for (let i = 0; i < n; i++) a[i] = half(dv.getUint16(o + 2 * i, true));
      W[e.name] = a;
    }
    const out = {};
    for (const kind of ['attention', 'grassmann']) out[kind] = new Model(kind, W, meta);
    return out;
  }

  class Model {
    constructor(kind, W, meta) {
      this.kind = kind; this.W = W; this.vocab = meta.vocab; this.T = meta.T; this.D = meta.D; this.L = meta.L; this.H = meta.H;
      this.R = meta.R; this.offsets = meta.offsets; this.ff = meta.models[kind].ff;
      this.index = new Map(this.vocab.map((c, i) => [c, i]));
      this.pi = []; this.pj = []; for (let i = 0; i < this.R; i++) for (let j = i + 1; j < this.R; j++) { this.pi.push(i); this.pj.push(j); }
      this.reset();
    }
    reset() { this.keys = []; this.vals = []; this.zs = []; for (let l = 0; l < this.L; l++) { this.keys.push([]); this.vals.push([]); this.zs.push([]); } this.length = 0; }
    encode(text) { return Array.from(text, c => this.index.has(c) ? this.index.get(c) : this.vocab.length - 1); }
    w(n) { const a = this.W[this.kind + '.' + n]; if (!a) throw new Error('missing ' + this.kind + '.' + n); return a; }
    lin(x, name, out, inp) {
      const W = this.w(name + '.weight'), b = this.w(name + '.bias'), y = new Float32Array(out);
      for (let o = 0; o < out; o++) { let s = b[o]; const r = o * inp; for (let i = 0; i < inp; i++) s += W[r + i] * x[i]; y[o] = s; }
      return y;
    }
    ln(x, name) {
      const g = this.w(name + '.weight'), b = this.w(name + '.bias'), n = x.length;
      let m = 0; for (const v of x) m += v; m /= n; let q = 0; for (const v of x) q += (v - m) * (v - m); q /= n;
      const inv = 1 / Math.sqrt(q + 1e-5), y = new Float32Array(n);
      for (let i = 0; i < n; i++) y[i] = (x[i] - m) * inv * g[i] + b[i];
      return y;
    }
    gelu(a) { for (let i = 0; i < a.length; i++) a[i] = 0.5 * a[i] * (1 + erf(a[i] / Math.SQRT2)); return a; }

    /** One letter in; knock = layer whose mixing is switched off (-1 for none). */
    step(token, knock = -1) {
      const { D, L, H, T } = this, t = this.length;
      if (t >= T) throw new Error('context full');
      const tok = this.w('tok'), pos = this.w('pos');
      let h = new Float32Array(D); for (let i = 0; i < D; i++) h[i] = tok[token * D + i] + pos[t * D + i];
      const layers = [];
      for (let l = 0; l < L; l++) {
        const p = 'b' + l + '.';
        if (this.kind === 'attention') {
          const qkv = this.lin(this.ln(h, p + 'ln1'), p + 'qkv', 3 * D, D), hd = D / H;
          this.keys[l].push(qkv.slice(D, 2 * D)); this.vals[l].push(qkv.slice(2 * D, 3 * D));
          const y = new Float32Array(D), att = [];
          for (let hh = 0; hh < H; hh++) {
            const s = new Float32Array(t + 1);
            for (let j = 0; j <= t; j++) { let d = 0; const k = this.keys[l][j]; for (let e = 0; e < hd; e++) d += qkv[hh * hd + e] * k[hh * hd + e]; s[j] = d / Math.sqrt(hd); }
            softmax(s);
            for (let j = 0; j <= t; j++) { const v = this.vals[l][j]; for (let e = 0; e < hd; e++) y[hh * hd + e] += s[j] * v[hh * hd + e]; }
            att.push(s);
          }
          if (l !== knock) { const o = this.lin(y, p + 'proj', D, D); for (let i = 0; i < D; i++) h[i] += o[i]; }
          const a = this.gelu(this.lin(this.ln(h, p + 'ln2'), p + 'fc1', this.ff, D)), f = this.lin(a, p + 'fc2', D, this.ff);
          for (let i = 0; i < D; i++) h[i] += f[i];
          layers.push({ mlp: a, attention: att });
        } else {
          const z = this.lin(h, p + 'red', this.R, D); this.zs[l].push(z);
          const np = this.pi.length, g = new Float32Array(D), parts = [], ang = [];
          let cnt = 0;
          this.offsets.forEach((d, oi) => {
            parts[oi] = null; ang[oi] = 0;
            if (t < d) return;
            const a = this.zs[l][t - d], pl = new Float32Array(np); let nn = 0;
            for (let k = 0; k < np; k++) { const v = a[this.pi[k]] * z[this.pj[k]] - a[this.pj[k]] * z[this.pi[k]]; pl[k] = v; nn += v * v; }
            const norm = Math.sqrt(nn); ang[oi] = norm; const inv = 1 / Math.max(norm, 1e-6);
            for (let k = 0; k < np; k++) pl[k] *= inv;
            const gd = this.lin(pl, p + 'plu', D, np); parts[oi] = gd; cnt++;
            for (let i = 0; i < D; i++) g[i] += gd[i];
          });
          if (cnt) for (let i = 0; i < D; i++) g[i] /= cnt;
          const gw = this.w(p + 'gate.weight'), gb = this.w(p + 'gate.bias'), al = new Float32Array(D);
          for (let i = 0; i < D; i++) {
            let s = gb[i]; const r = i * 2 * D;
            for (let j = 0; j < D; j++) s += gw[r + j] * h[j] + gw[r + D + j] * g[j];
            al[i] = l === knock ? 1 : 1 / (1 + Math.exp(-s));
          }
          const pull = parts.map(gd => { if (!gd) return 0; let s = 0; for (let i = 0; i < D; i++) { const v = (1 - al[i]) * gd[i] / cnt; s += v * v; } return Math.sqrt(s); });
          const mix = new Float32Array(D); for (let i = 0; i < D; i++) mix[i] = al[i] * h[i] + (1 - al[i]) * g[i];
          const hh = this.ln(mix, p + 'ln1');
          const a = this.gelu(this.lin(hh, p + 'fc1', this.ff, D)), f = this.lin(a, p + 'fc2', D, this.ff);
          for (let i = 0; i < D; i++) hh[i] += f[i];
          h = this.ln(hh, p + 'ln2');
          let keep = 0; for (const v of al) keep += v;
          layers.push({ mlp: a, alpha: al, keep: keep / D, offsetPull: pull, offsetAngle: ang });
        }
      }
      const x = this.ln(h, 'lnf'), V = this.vocab.length, logits = new Float32Array(V);
      for (let v = 0; v < V; v++) { let s = 0; for (let i = 0; i < D; i++) s += x[i] * tok[v * D + i]; logits[v] = s; }
      this.lastLogits = logits.slice();
      this.length++;
      return { char: this.vocab[token], probs: softmax(logits), layers };
    }
  }

  const api = { loadAll, half, Model };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DuelCore = api;
})(typeof self !== 'undefined' ? self : this);
