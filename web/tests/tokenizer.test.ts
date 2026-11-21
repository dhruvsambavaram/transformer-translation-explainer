// Checks the TypeScript BPE tokenizer against SentencePiece's own ids (exported by scripts/export_web.py).
// Run with: npm test
import { readFileSync } from 'node:fs'
import { Tokenizer, type VocabFile } from '../src/lib/tokenizer.ts'

const vocab: VocabFile = JSON.parse(readFileSync(new URL('../public/model/fr_vocab.json', import.meta.url), 'utf8'))
const cases: { text: string; ids: number[] }[] = JSON.parse(
  readFileSync(new URL('./tokenizer_cases.json', import.meta.url), 'utf8'))

const tok = new Tokenizer(vocab)
let failures = 0
for (const c of cases) {
  const got = tok.encode(c.text)
  if (JSON.stringify(got) !== JSON.stringify(c.ids)) {
    if (failures++ < 5) console.error('MISMATCH', c.text, '\n  expected', c.ids, '\n  got     ', got)
  }
}
console.log(`${cases.length - failures}/${cases.length} sentences tokenized identically to SentencePiece`)
process.exit(failures ? 1 : 0)
