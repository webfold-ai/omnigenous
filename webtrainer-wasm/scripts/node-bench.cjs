const { FoldLm } = require("../node-pkg/webtrainer_wasm.js");
const { readFileSync } = require("node:fs");
const corpus = new Uint8Array(readFileSync(process.argv[2] || "web/tinyshakespeare.txt"));
const t0 = performance.now();
const m = FoldLm.train(corpus, { ctx: 2, modes: 12, codebook: 32, nmax: 255, lambda: 0.3, stride: 1, maxRows: 400000, shards: 16, seed: 0x5EED1234ABCD0001, lift: 3 });
const trainWall = performance.now() - t0;
const met = m.metrics();
const g0 = performance.now();
const text = m.generate("KING RICHARD:", 2000, 0.7, 40);
const genWall = performance.now() - g0;
const u0 = performance.now();
const u = m.unlearn(0);
const unlearnWall = performance.now() - u0;
const after = m.val_nats();
const sgd = m.sgd_baseline(200, 0.003, 1024);
console.log(JSON.stringify({
  train_wall_ms: +trainWall.toFixed(2), lift_ms: met.lift_ms, fold_ms: met.fold_ms, solve_ms: met.solve_ms,
  rows: met.rows, design_width: met.design_width, cone_fraction_r8: met.cone_fraction_r8,
  val_nats: met.val_nats_per_token, val_ppl: Math.exp(met.val_nats_per_token),
  unlearn_ms: u.ms, unlearn_wall_ms: +unlearnWall.toFixed(2), val_nats_after_unlearn: after,
  generate_wall_ms: +genWall.toFixed(2), generate_tok_per_s: +(2000/(genWall/1000)).toFixed(0),
  sgd_val_nats: sgd.valNats, sgd_ms: sgd.ms,
  sample: text.slice(0, 220),
}, null, 1));
