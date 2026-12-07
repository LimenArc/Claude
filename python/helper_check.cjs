// Runs the iPhone page's own GPT-2 engine (gpt2-core.js) in Node on the package the Fold builds,
// and compares tokenizer ids and greedy writing with Hugging Face transformers.
// usage: node helper_check.cjs <package.bin> <reference.json>
const fs = require('fs'), path = require('path');
const core = require(path.join(__dirname, '../android/app/src/main/assets/remote-web/gpt2-core.js'));
const assets = path.join(__dirname, '../android/app/src/main/assets');
(async () => {
  const [pkgPath, refPath] = process.argv.slice(2);
  const ref = JSON.parse(fs.readFileSync(refPath, 'utf8'));
  const tok = new core.Tokenizer(fs.readFileSync(path.join(assets, 'vocab.json'), 'utf8'), fs.readFileSync(path.join(assets, 'merges.txt'), 'utf8'));
  let ok = true;
  for (const [t, ids] of Object.entries(ref.tok)) {
    const got = tok.encode(t), same = JSON.stringify(got) === JSON.stringify(ids);
    const back = tok.decode(got) === t;
    console.log(`tokenizer ${same && back ? 'same' : 'DIFFERENT'}: ${JSON.stringify(t)}`);
    if (!same || !back) { ok = false; console.log('  want', ids, '\n  got ', got); }
  }
  const b = fs.readFileSync(pkgPath);
  const buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  const model = new core.Model(core.loadPackage(buf));
  let tps = [], agree = 0, in5 = 0, total = 0;
  for (const [p, r] of Object.entries(ref.gen)) {
    const ids = [];
    const t0 = Date.now();
    model.reset();
    const pids = tok.encode(p); let lg;
    for (let i = 0; i < pids.length; i++) lg = model.step(pids[i], i === pids.length - 1);
    const t1 = Date.now();
    for (let n = 0; n < r.ids.length; n++) { const id = core.sample(lg, 0); ids.push(id); lg = model.step(id, true); }
    const sec = (Date.now() - t1) / 1000; tps.push(r.ids.length / sec);
    let same = 0; while (same < ids.length && ids[same] === r.ids[same]) same++;
    // Teacher forced: feed the reference's own words and ask for the next one at each step,
    // so one early near-tie doesn't send the two runs down different roads.
    model.reset(); let a = 0, f = 0;
    const seq = pids.concat(r.ids);
    for (let i = 0; i < seq.length - 1; i++) {
      const l = model.step(seq[i], i >= pids.length - 1);
      if (!l) continue;
      const k = i - (pids.length - 1), best = core.sample(l, 0);
      if (best === r.top5[k][0]) a++;
      let top = []; for (let v = 0; v < l.length; v++) { top.push(v); if (top.length > 5) { top.sort((x, y) => l[y] - l[x]); top.pop(); } }
      if (top.includes(r.top5[k][0])) f++;
    }
    const n = r.ids.length; agree += a; in5 += f; total += n;
    console.log(`${JSON.stringify(p)}\n  8-bit on phone engine: ${JSON.stringify(tok.decode(ids))}\n  reference:             ${JSON.stringify(r.text)}\n  greedy: first ${same} of ${n} identical · next-word pick matches ${a}/${n}, reference pick in our top 5 ${f}/${n} · ${(n / sec).toFixed(1)} tok/s (prompt ${t1 - t0} ms)`);
    if (same < 2) ok = false;
  }
  console.log(`overall next-word agreement ${(100 * agree / total).toFixed(1)}%, top-5 ${(100 * in5 / total).toFixed(1)}%`);
  if (agree / total < 0.85 || in5 / total < 0.97) ok = false;
  // The streaming path the worker uses, end to end, must match the step loop above.
  let streamed = '';
  const g = await core.generate(model, tok, 'The capital of France is', 8, 0, s => { streamed += s; }, () => false);
  console.log(`generate(): ${JSON.stringify(streamed)} · ${g.tps.toFixed(1)} tok/s`);
  if (!streamed.startsWith(' the capital of')) ok = false;
  console.log(ok ? 'PASS' : 'FAIL');
  process.exit(ok ? 0 : 1);
})();
