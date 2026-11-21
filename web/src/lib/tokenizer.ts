// A small re-implementation of SentencePiece BPE *encoding* (and decoding) so the
// French sentence can be tokenized in the browser exactly like in Python.
// Verified against sentencepiece on the 1,000 Multi30k test sentences (npm test).

export interface VocabFile {
  normalizer: string
  add_dummy_prefix: boolean
  remove_extra_whitespaces: boolean
  pieces: [string, number, number][] // [piece, score, type]; type 1 = normal
}

export const PAD = 0, UNK = 1, BOS = 2, EOS = 3
const SPACE = '▁' // ▁

export class Tokenizer {
  readonly pieces: string[]
  private ids = new Map<string, number>()
  private scores: number[]
  private vocab: VocabFile

  constructor(vocab: VocabFile) {
    this.vocab = vocab
    this.pieces = vocab.pieces.map((p) => p[0])
    this.scores = vocab.pieces.map((p) => p[1])
    vocab.pieces.forEach(([piece, , type], i) => {
      if (type === 1) this.ids.set(piece, i)
    })
  }

  normalize(text: string): string {
    let t = text.normalize('NFKC')
    if (this.vocab.remove_extra_whitespaces) t = t.trim().replace(/\s+/g, ' ')
    t = t.replace(/ /g, SPACE)
    if (this.vocab.add_dummy_prefix && t.length) t = SPACE + t
    return t
  }

  /** Normalized text -> list of BPE pieces (strings). */
  encodePieces(text: string): string[] {
    const syms = Array.from(this.normalize(text))
    // Repeatedly merge the adjacent pair whose concatenation is the best-scoring vocab piece.
    for (;;) {
      let best = -1, bestScore = -Infinity
      for (let i = 0; i + 1 < syms.length; i++) {
        const id = this.ids.get(syms[i] + syms[i + 1])
        if (id !== undefined && this.scores[id] > bestScore) {
          bestScore = this.scores[id]
          best = i
        }
      }
      if (best < 0) break
      syms.splice(best, 2, syms[best] + syms[best + 1])
    }
    return syms
  }

  encode(text: string): number[] {
    const out: number[] = []
    for (const p of this.encodePieces(text)) {
      const id = this.ids.get(p) ?? UNK
      // SentencePiece collapses consecutive unknown characters into one <unk>.
      if (id === UNK && out[out.length - 1] === UNK) continue
      out.push(id)
    }
    return out
  }

  decode(ids: number[]): string {
    return ids
      .filter((i) => i > EOS)
      .map((i) => this.pieces[i])
      .join('')
      .replace(new RegExp(SPACE, 'g'), ' ')
      .trim()
  }

  /** Human-readable label for a single piece, e.g. "▁chien" -> "_chien". */
  label(id: number): string {
    if (id === BOS) return '<bos>'
    if (id === EOS) return '<eos>'
    if (id === PAD) return '<pad>'
    if (id === UNK) return '<unk>'
    return (this.pieces[id] ?? '?').replace(new RegExp(SPACE, 'g'), '_')
  }
}
