// Checks remote-web/duel-core.js against the training script's reference outputs in duel.json.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const dir = process.argv[2] || 'android/app/src/main/assets/remote-web';
const core = require(`${process.cwd()}/${dir}/duel-core.js`);
const meta = JSON.parse(readFileSync(`${dir}/duel.json`, 'utf8'));
const b = readFileSync(`${dir}/duel.bin`);
const models = core.loadAll(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), meta);
let bad = 0;
for (const [kind, m] of Object.entries(models)) {
  const ref = meta.ref[kind]; m.reset(); let last;
  for (const t of m.encode(meta.ref_prompt)) last = m.step(t);
  const worst = Math.max(...ref.logits.map((v, i) => Math.abs(v - m.lastLogits[i])));
  const mlp = Math.max(...ref.mlp_last_l0.map((v, i) => Math.abs(v - last.layers[0].mlp[i])));
  const mix = kind === 'attention'
    ? Math.max(...ref.att_last_l0_h0.map((v, i) => Math.abs(v - last.layers[0].attention[0][i])))
    : Math.max(...ref.alpha_last_l0.map((v, i) => Math.abs(v - last.layers[0].alpha[i])));
  const ok = worst < 2e-2 && mlp < 2e-2 && mix < 2e-3;
  if (!ok) bad++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${kind}: logits ${worst.toExponential(2)}, mlp ${mlp.toExponential(2)}, mixing ${mix.toExponential(2)}`);
}
process.exit(bad ? 1 : 0);
