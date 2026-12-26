/* Fold Lab in the browser: the page talks to the model running in this browser (worker.js) instead of to a Fold.
   Same calls and the same streamed events as the Fold's server, so every screen works unchanged. */
'use strict';
window.FOLDLAB_LOCAL = true;
const Local = (() => {
  let w = null, seq = 0, info = null, loading = null, heapMB = 0;
  const pending = new Map();
  function start() {
    if (w) return;
    w = new Worker('worker.js');
    w.onmessage = e => { const m = e.data, p = pending.get(m.id); if (m.ev && m.ev.heapMB) heapMB = m.ev.heapMB; if (m.info && m.info.heapMB) heapMB = m.info.heapMB; if (!p) return; if (m.ev) p.onEvent && p.onEvent(m.ev); if (m.end || m.error) { pending.delete(m.id); m.error ? p.reject(new Error(m.error)) : p.resolve(m); } };
    w.onerror = e => { for (const p of pending.values()) p.reject(new Error('The model stopped: ' + (e.message || 'out of memory?'))); pending.clear(); };
  }
  function ask(msg, onEvent) { start(); const id = ++seq; return new Promise((resolve, reject) => { pending.set(id, { resolve, reject, onEvent }); w.postMessage(Object.assign({ id }, msg)); }); }
  // Qwen3 0.6B first; if this browser runs out of memory for it, the smaller SmolLM2 360M (no tools, same read-outs).
  function load(onProgress) {
    if (!loading) loading = (async () => {
      try { info = (await ask({ op: 'load', base: 'model/' }, ev => onProgress && onProgress(ev))).info; }
      catch (e) {
        if (!(await fetch('lite/model.json', { method: 'HEAD' }).then(r => r.ok, () => false))) throw e;
        if (w) w.terminate(); w = null; pending.clear();
        onProgress && onProgress({ load: 'lite' });
        info = (await ask({ op: 'load', base: 'lite/' }, ev => onProgress && onProgress(ev))).info;
        info.lite = true;
      }
      return info;
    })().catch(e => { loading = null; throw e; });
    return loading;
  }
  function infoJson() {
    const i = info || {};
    return {
      phone: 'This browser', queue: 0, people: 1, local: true,
      chat: { ready: !!info, model: i.model || null, kinds: i.kinds || [], heads: i.heads || 0, steerLayer: i.steerLayer ?? -1 },
      imagine: { ready: false }, lab: { ready: false, model: 'GPT-2 small', layers: 12, heads: 12, neurons: 3072 },
      dials: i.dials || [], concepts: i.concepts || [], features: i.features || {},
      vitals: { appRamMb: heapMB || -1, freeRamMb: 0, totalRamMb: 0, tps: 0, busy: false }, helpers: [],
    };
  }
  return {
    load,
    async call(path, body) {
      if (path === '/api/login') return { token: 'local' };
      if (path === '/api/info') return infoJson();
      if (path === '/api/chat/stop') { if (w) w.postMessage({ op: 'stop' }); return {}; }
      if (path === '/api/why') { await load(); const m = await ask({ op: 'why', req: body }); if (!m.result) throw new ApiError(400, 'Couldn\u2019t work that one out. Try another word.'); return m.result; }
      if (path.startsWith('/api/helper')) return {};
      throw new ApiError(400, 'That needs the Fold. This browser version runs chat, dials and the read-outs.');
    },
    async stream(path, body, onEvent, signal) {
      if (path !== '/api/chat') throw new ApiError(400, 'That needs the Fold. This browser version runs chat, dials and the read-outs.');
      await load();
      const onAbort = () => w && w.postMessage({ op: 'stop' });
      signal && signal.addEventListener('abort', onAbort);
      try { await ask({ op: 'chat', req: body }, onEvent); }
      finally { signal && signal.removeEventListener('abort', onAbort); }
      if (signal && signal.aborted) { const e = new Error('stopped'); e.name = 'AbortError'; throw e; }
    },
  };
})();
