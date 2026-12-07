/* Runs GPT-2 small on this phone, off the page's main thread so the page stays smooth.
 * Messages in:  {cmd:'load', token}  {cmd:'gen', id, prompt, max, temperature}  {cmd:'stop'}
 * Messages out: {type:'progress', got, total}  {type:'ready', mb, cached}  {type:'tok', id, t}  {type:'done', id, tps, tokens}  {type:'error', id, msg} */
importScripts('gpt2-core.js');
let model = null, tok = null, stop = false;

const DB = 'foldlab-helper', STORE = 'files', KEY = 'gpt2-web-q8';
function idb() {
  return new Promise((res, rej) => { const r = indexedDB.open(DB, 1); r.onupgradeneeded = () => r.result.createObjectStore(STORE); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
}
async function idbGet(k) { try { const db = await idb(); return await new Promise(res => { const r = db.transaction(STORE).objectStore(STORE).get(k); r.onsuccess = () => res(r.result || null); r.onerror = () => res(null); }); } catch { return null; } }
async function idbPut(k, v) { try { const db = await idb(); await new Promise(res => { const t = db.transaction(STORE, 'readwrite'); t.objectStore(STORE).put(v, k); t.oncomplete = res; t.onerror = res; t.onabort = res; }); } catch {} }

async function fetchText(path, token) { const r = await fetch(path, { headers: { 'X-Lab-Token': token }, cache: 'no-store' }); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || 'The Fold answered ' + r.status); return r.text(); }

async function load(token) {
  const [vocab, merges] = await Promise.all([fetchText('/api/helper/vocab', token), fetchText('/api/helper/merges', token)]);
  tok = new GPT2Core.Tokenizer(vocab, merges);
  let buf = await idbGet(KEY), cached = !!buf;
  if (buf) { try { model = new GPT2Core.Model(GPT2Core.loadPackage(buf)); } catch { buf = null; cached = false; } }
  if (!buf) {
    const r = await fetch('/api/helper/model', { headers: { 'X-Lab-Token': token }, cache: 'no-store' });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || 'The Fold answered ' + r.status);
    const total = +r.headers.get('Content-Length') || 0;
    const out = new Uint8Array(total || 130e6); let got = 0, last = 0;
    const rd = r.body.getReader();
    for (;;) {
      const { value, done } = await rd.read(); if (done) break;
      out.set(value, got); got += value.length;
      if (got - last > 2e6) { last = got; postMessage({ type: 'progress', got, total }); }
    }
    buf = out.buffer.slice(0, got);
    model = new GPT2Core.Model(GPT2Core.loadPackage(buf));
    await idbPut(KEY, buf);
  }
  postMessage({ type: 'ready', mb: Math.round(buf.byteLength / 1e6), cached });
}

onmessage = async e => {
  const m = e.data;
  try {
    if (m.cmd === 'load') await load(m.token);
    else if (m.cmd === 'stop') stop = true;
    else if (m.cmd === 'gen') {
      if (!model) throw new Error('Not loaded');
      stop = false;
      const r = await GPT2Core.generate(model, tok, m.prompt, m.max || 40, m.temperature ?? .8, t => postMessage({ type: 'tok', id: m.id, t }), () => stop);
      postMessage({ type: 'done', id: m.id, tps: r.tps || 0, tokens: r.tokens || 0 });
    }
  } catch (err) { postMessage({ type: 'error', id: m.id, msg: String(err && err.message || err) }); }
};
