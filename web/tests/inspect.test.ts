// Token-inspector numbers must match PyTorch (values from transformer_mt with the same checkpoint).
// Run with: npx tsx tests/inspect.test.ts
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'
import * as ort from 'onnxruntime-web/wasm'
import { Translator } from '../src/lib/translator'
import { STATS_BY_MODEL, attnRows, cosine, firstContentWord, journey, softmax, takeaways } from '../src/lib/inspect'

ort.env.wasm.numThreads = 1
const dir = fileURLToPath(new URL('../public/model/', import.meta.url))
globalThis.fetch = (async (p: string | URL) => new Response(readFileSync(String(p)))) as typeof fetch

assert.equal(cosine([1, 0], [0, 1]), 0)
assert.ok(Math.abs(cosine([1, 2], [2, 4]) - 1) < 1e-9)

const tr = await Translator.load(dir)
const src = await tr.encode('Un chien noir court dans la neige.')
const i = src.labels.indexOf('_chien')
assert.equal(i, 2)
const st = journey(src, i)
const close = (a: number | null, b: number, tol = 0.01) => assert.ok(a !== null && Math.abs(a - b) < tol, `${a} != ${b}`)
close(st[0].norm, 118.0, 0.1); close(st[1].norm, 11.4, 0.1); close(st[2].norm, 12.9, 0.1)
close(st[1].cosPrev, 0.91); close(st[2].cosPrev, 0.85); close(st[2].cosStart, 0.71)
close(st[2].cosAll[3], 0.39) // _chien vs _noir after layer 2
// layer-1 heads each copy one token (which one varies by sentence; see scripts/encoder_stats.py)
assert.deepEqual(attnRows(src, 0, i).slice(1).map((r) => r.indexOf(Math.max(...r))), [2, 1, 3, 5])
const tk = takeaways(src, src.labels.indexOf('_court'))
assert.ok(tk.l1.sharp)
assert.equal(src.labels[tk.nearest!.j], '_chien')
assert.equal(tk.nearest!.rank, 'notable (top 10%)')
close(tk.identity.cos, 0.59)
assert.equal(src.labels[firstContentWord(src.labels)], '_chien') // auto-opened after Try
assert.ok(Math.abs(softmax([1, 2, 3]).reduce((a, b) => a + b, 0) - 1) < 1e-9)

// The fixed-init model: layer-1 input is the right size, so its heads blend instead of copying one token.
const fx = await Translator.load(fileURLToPath(new URL('../public/model-fixed/', import.meta.url)))
const fsrc = await fx.encode('Un chien noir court dans la neige.')
const fst = journey(fsrc, 2)
assert.ok(fst[0].norm < 20, `fixed-model input length ${fst[0].norm}`)
const ftk = takeaways(fsrc, 2, STATS_BY_MODEL.fixed)
assert.ok(!ftk.l1.sharp && ftk.l1.picks.every((p) => p.weight < 0.9), 'fixed-model layer 1 should not be one-hot')
console.log('fixed model: input length', fst[0].norm.toFixed(1), '· layer-1 max weights', ftk.l1.picks.map((p) => p.weight.toFixed(2)).join(' '))
console.log('token inspector matches PyTorch')
