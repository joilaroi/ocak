"use strict";
// Adaptado de laboratorio/testes/ui.cjs: corre o código real extraído de ui.html (UI=caminho). Não é prova DOM.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), vm = require("node:vm");
const src = fs.readFileSync(process.env.UI || "crates/ocak-server/src/ui.html", "utf8");
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i); assert.ok(i >= 0 && j > i, a); return src.slice(i, j); };
test("métricas: zero e lacunas", () => {
  const ctx = vm.createContext({});
  vm.runInContext(cut("function statsText(m) {", "function messageView("), ctx);
  const f = t => ctx.statsText({ timings: t });
  for (const t of [undefined, null, {}]) assert.equal(f(t), "");
  assert.equal(f({ predicted_n: 0, predicted_per_second: 0 }), "0 tok @ 0.0/s");
  assert.equal(f({ predicted_n: 12 }), "12 tok");
  for (const x of [null, -1, NaN, Infinity, "3"]) {
    assert.equal(f({ predicted_n: 12, predicted_per_second: x }), "12 tok");
    assert.equal(f({ predicted_n: x }), "");
    assert.equal(f({ prompt_n: x }), "");
  }
  assert.equal(f({ prompt_n: 0, cache_n: 0, prompt_per_second: 0 }), "0 prompt tok (0 cached) @ 0/s");
  assert.equal(f({ prompt_n: 5 }), "5 prompt tok");
  assert.equal(f({ prompt_n: 5, prompt_ms: 0, prompt_per_second: 0 }), "5 prompt tok");
  assert.equal(f({ prompt_n: 5, prompt_ms: 9, prompt_per_second: 0 }), "5 prompt tok @ 0/s");
  assert.equal(f({ predicted_n: 0, predicted_ms: 0, predicted_per_second: 0 }), "0 tok");
  assert.equal(f({ mtp_drafted: 0, mtp_accepted: 0 }), "");
  assert.equal(f({ mtp_drafted: 4, mtp_accepted: 0 }), "MTP 0/4");
  assert.equal(f({ mtp_drafted: 4 }), "MTP n/a/4");
});
