// Runs the ONNX models in Node with onnxruntime-web and checks the in-browser greedy / beam
// decoders reproduce the Python outputs in public/model/examples.json.  Run with: npm run test:model
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import * as ort from 'onnxruntime-web/wasm'
import { Translator } from '../src/lib/translator'

ort.env.wasm.numThreads = 1
const dir = fileURLToPath(new URL('../public/model/', import.meta.url))
// Serve model files from disk instead of over HTTP.
globalThis.fetch = (async (p: string | URL) => new Response(readFileSync(String(p)))) as typeof fetch

const tr = await Translator.load(dir)
const examples = JSON.parse(readFileSync(dir + 'examples.json', 'utf8')).slice(0, 20)
let bad = 0
for (const ex of examples) {
  const g = await tr.translate(ex.fr, 'greedy')
  const b = await tr.translate(ex.fr, 'beam')
  if (g.text !== ex.greedy) { bad++; console.error('greedy', JSON.stringify(g.text), '!=', JSON.stringify(ex.greedy)) }
  if (b.text !== ex.beam) { bad++; console.error('beam  ', JSON.stringify(b.text), '!=', JSON.stringify(ex.beam)) }
}
console.log(`${examples.length * 2 - bad}/${examples.length * 2} translations match PyTorch`)
process.exit(bad ? 1 : 0)
