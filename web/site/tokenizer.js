/* Byte-level BPE tokenizer from a Hugging Face tokenizer.json (Qwen, SmolLM, Llama 3, GPT-2 style).
   A port of the app's HfTokenizer.kt, so the browser version reads text exactly as the app does. */
'use strict';
class HfTokenizer {
  constructor(j) {
    const printable = new Set();
    for (let c = 33; c <= 126; c++) printable.add(c);
    for (let c = 161; c <= 172; c++) printable.add(c);
    for (let c = 174; c <= 255; c++) printable.add(c);
    this.byteEnc = new Array(256); this.byteDec = new Map();
    let extra = 0;
    for (let b = 0; b < 256; b++) {
      const ch = String.fromCharCode(printable.has(b) ? b : 256 + extra++);
      this.byteEnc[b] = ch; this.byteDec.set(ch, b);
    }
    const model = j.model;
    if ((model.type || 'BPE') !== 'BPE') throw new Error('only byte-level BPE tokenizers are supported');
    this.ignoreMerges = !!model.ignore_merges;
    this.vocab = new Map(Object.entries(model.vocab));
    let maxId = 0;
    for (const v of this.vocab.values()) if (v > maxId) maxId = v;
    this.ranks = new Map();
    model.merges.forEach((m, i) => this.ranks.set(Array.isArray(m) ? m[0] + ' ' + m[1] : m, i));
    this.added = new Map(); this.addedById = new Map();
    for (const t of j.added_tokens || []) { this.added.set(t.content, t.id); this.addedById.set(t.id, t.content); if (t.id > maxId) maxId = t.id; }
    this.decoder = new Array(maxId + 1);
    for (const [k, id] of this.vocab) this.decoder[id] = k;
    const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    this.addedRx = this.added.size ? new RegExp([...this.added.keys()].sort((a, b) => b.length - a.length).map(esc).join('|'), 'g') : null;
    const norm = j.normalizer;
    this.nfc = !!norm && norm.type === 'NFC';
    if (norm && norm.type !== 'NFC') throw new Error('normalizer ' + norm.type + ' is not supported');
    this.steps = [];
    const add = p => {
      if (p.type === 'Sequence') p.pretokenizers.forEach(add);
      else if (p.type === 'Split') {
        const rx = p.pattern.Regex != null ? HfTokenizer.regex(p.pattern.Regex) : new RegExp(esc(p.pattern.String), 'gu');
        this.steps.push({ k: 'split', rx, remove: p.behavior === 'Removed' });
      } else if (p.type === 'Digits') this.steps.push({ k: 'split', rx: p.individual_digits ? /\p{N}/gu : /\p{N}+/gu, remove: false });
      else if (p.type === 'ByteLevel') this.steps.push({ k: 'byte', useRegex: p.use_regex !== false, prefix: !!p.add_prefix_space });
      else throw new Error('pre-tokenizer ' + p.type + ' is not supported');
    };
    if (j.pre_tokenizer) add(j.pre_tokenizer);
    this.cache = new Map();
  }
  /** Oniguruma/Rust regex to JavaScript: (?i:...) groups become explicit [xX] letters. */
  static regex(p) {
    let out = '', i = 0;
    while (i < p.length) {
      if (p.startsWith('(?i:', i)) {
        let depth = 1, j = i + 4, body = '';
        while (j < p.length && depth) { const c = p[j]; if (c === '\\') { body += c + p[j + 1]; j += 2; continue; } if (c === '(') depth++; if (c === ')') depth--; if (depth) body += c; j++; }
        out += '(?:' + body.replace(/[a-zA-Z]/g, ch => '[' + ch.toLowerCase() + ch.toUpperCase() + ']') + ')';
        i = j; continue;
      }
      if (p[i] === '\\') { out += p[i] + p[i + 1]; i += 2; continue; }
      out += p[i++];
    }
    return new RegExp(out, 'gu');
  }
  static GPT2 = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  idOf(t) { return this.added.has(t) ? this.added.get(t) : this.vocab.get(t); }
  encode(text) {
    const out = [];
    let pos = 0;
    if (this.addedRx) {
      this.addedRx.lastIndex = 0; let m;
      while ((m = this.addedRx.exec(text))) { this.ordinary(text.slice(pos, m.index), out); out.push(this.added.get(m[0])); pos = m.index + m[0].length; }
    }
    this.ordinary(text.slice(pos), out);
    return out;
  }
  static split(pieces, rx, remove) {
    const res = [];
    for (const s of pieces) {
      let last = 0; rx.lastIndex = 0; let m;
      while ((m = rx.exec(s))) {
        if (m[0].length === 0) { rx.lastIndex++; continue; }
        if (m.index > last) res.push(s.slice(last, m.index));
        if (!remove) res.push(m[0]);
        last = m.index + m[0].length;
      }
      if (last < s.length) res.push(s.slice(last));
    }
    return res;
  }
  ordinary(raw, out) {
    if (!raw) return;
    let pieces = [this.nfc ? raw.normalize('NFC') : raw];
    for (const st of this.steps) {
      if (st.k === 'split') pieces = HfTokenizer.split(pieces, st.rx, st.remove);
      else {
        if (st.prefix) pieces = pieces.map((s, i) => (i === 0 && !s.startsWith(' ') ? ' ' + s : s));
        if (st.useRegex) pieces = HfTokenizer.split(pieces, HfTokenizer.GPT2, false);
      }
    }
    const enc = new TextEncoder();
    for (const piece of pieces) {
      let w = '';
      for (const b of enc.encode(piece)) w += this.byteEnc[b];
      for (const id of this.bpe(w)) out.push(id);
    }
  }
  bpe(word) {
    const c = this.cache.get(word); if (c) return c;
    if (this.ignoreMerges && this.vocab.has(word)) { const r = [this.vocab.get(word)]; this.cache.set(word, r); return r; }
    let parts = [...word];
    while (parts.length > 1) {
      let best = Infinity, bi = -1;
      for (let i = 0; i < parts.length - 1; i++) { const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]); if (r !== undefined && r < best) { best = r; bi = i; } }
      if (bi < 0) break;
      const a = parts[bi], b = parts[bi + 1], merged = [];
      for (let i = 0; i < parts.length;) { if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { merged.push(a + b); i += 2; } else merged.push(parts[i++]); }
      parts = merged;
    }
    const ids = parts.map(p => { const v = this.vocab.get(p); if (v === undefined) throw new Error('piece not in vocab: ' + p); return v; });
    if (this.cache.size < 100000) this.cache.set(word, ids);
    return ids;
  }
  decode(ids) {
    const bytes = [];
    const enc = new TextEncoder();
    for (const id of ids) {
      const a = this.addedById.get(id);
      if (a !== undefined) { for (const b of enc.encode(a)) bytes.push(b); continue; }
      const s = this.decoder[id]; if (s === undefined) continue;
      for (const ch of s) { const b = this.byteDec.get(ch); if (b !== undefined) bytes.push(b); }
    }
    return new TextDecoder().decode(new Uint8Array(bytes));
  }
  tokenText(id) { return this.decode([id]); }
}
if (typeof module !== 'undefined') module.exports = { HfTokenizer };
