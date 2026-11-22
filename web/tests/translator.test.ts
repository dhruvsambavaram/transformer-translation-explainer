// Runs the ONNX models in Node with onnxruntime-web and checks the in-browser greedy / beam
// decoders reproduce the Python outputs in public/{model,model-fixed}/examples.json.  Run with: npm run test:model
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import * as ort from 'onnxruntime-web/wasm'
import { Translator } from '../src/lib/translator'

ort.env.wasm.numThreads = 1
// Serve model files from disk instead of over HTTP.
globalThis.fetch = (async (p: string | URL) => new Response(readFileSync(String(p)))) as typeof fetch

let bad = 0
for (const name of ['model', 'model-fixed']) {
  const dir = fileURLToPath(new URL(`../public/${name}/`, import.meta.url))
  const tr = await Translator.load(dir)
  const examples = JSON.parse(readFileSync(dir + 'examples.json', 'utf8')).slice(0, 20)
  let wrong = 0
  for (const ex of examples) {
    const g = await tr.translate(ex.fr, 'greedy')
    const b = await tr.translate(ex.fr, 'beam')
    if (g.text !== ex.greedy) { wrong++; console.error(name, 'greedy', JSON.stringify(g.text), '!=', JSON.stringify(ex.greedy)) }
    if (b.text !== ex.beam) { wrong++; console.error(name, 'beam  ', JSON.stringify(b.text), '!=', JSON.stringify(ex.beam)) }
  }
  console.log(`${name}: ${examples.length * 2 - wrong}/${examples.length * 2} translations match PyTorch`)
  bad += wrong
}
process.exit(bad ? 1 : 0)
