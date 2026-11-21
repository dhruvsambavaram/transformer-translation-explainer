// Step-by-step inference with ONNX Runtime Web.
//   encode(text)          -> runs the encoder once and keeps the "memory" for the decoder
//   forward(src, prefix)  -> ONE decoder forward pass: next-token log-probs + every internal tensor we draw
//   pickGreedy / sample / beamStep build on forward() to generate one word per click.
import * as ort from 'onnxruntime-web/wasm'
import { BOS, EOS, PAD, Tokenizer, type VocabFile } from './tokenizer'

export type Matrix = number[][]
/** [layer][head][query][key] */
export type Attn = Matrix[][]

export const MAX_LEN = 64
export const ALPHA = 0.6

export interface EncodedSource {
  text: string
  ids: number[]
  labels: string[]
  tokEmbed: Matrix // [S][128] token embedding * sqrt(128)
  posEnc: Matrix // [S][128]
  embed: Matrix // [S][128] token + position
  hidden: Matrix[] // [layer][S][128] output of each encoder layer (last = memory)
  attn: Attn // [2][4][S][S] softmax weights
  scores: Attn // [2][4][S][S] raw Q·Kᵀ/√d
  ms: number
  /** @internal */ srcT: ort.Tensor
  /** @internal */ memT: ort.Tensor
}

export interface DecoderPass {
  inputIds: number[] // <bos> + English so far
  inputLabels: string[]
  logp: Float32Array // next-token log-probabilities (4,000)
  embed: Matrix // [T][128]
  hidden: Matrix[] // [layer][T][128]
  selfAttn: Attn // [2][4][T][T]
  selfScores: Attn
  crossAttn: Attn // [2][4][T][S]
  crossScores: Attn
  ms: number
}

export interface Candidate { id: number; label: string; p: number }

export interface Hyp { ids: number[]; logp: number }
export interface BeamCandidate extends Hyp { parent: number; token: number; score: number; kept: boolean; done: boolean }
export interface BeamStep {
  before: Hyp[]
  passes: (DecoderPass | null)[] // one per beam in `before` (null = beam already finished)
  candidates: BeamCandidate[] // sorted best-first; kept ones become the next beams
  after: Hyp[]
}

const ids64 = (ids: number[]) => new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length])

function toMatrix(data: Float32Array, rows: number, cols: number, offset = 0): Matrix {
  const m: Matrix = []
  for (let r = 0; r < rows; r++) m.push(Array.from(data.subarray(offset + r * cols, offset + (r + 1) * cols)))
  return m
}
/** [L, 1, H, A, B] tensor -> [L][H][A][B] */
function toAttn(t: ort.Tensor): Attn {
  const [L, , H, A, B] = t.dims as number[]
  const d = t.data as Float32Array
  return Array.from({ length: L }, (_, l) => Array.from({ length: H }, (_, h) => toMatrix(d, A, B, (l * H + h) * A * B)))
}
/** [L, 1, N, D] tensor -> [L][N][D] */
function toLayers(t: ort.Tensor): Matrix[] {
  const [L, , N, D] = t.dims as number[]
  const d = t.data as Float32Array
  return Array.from({ length: L }, (_, l) => toMatrix(d, N, D, l * N * D))
}

export const beamScore = (h: Hyp) => (h.ids.length ? h.logp / Math.pow(h.ids.length, ALPHA) : 0)
export const isDone = (ids: number[]) => ids.at(-1) === EOS || ids.length >= MAX_LEN

export class Translator {
  private constructor(
    private enc: ort.InferenceSession,
    private dec: ort.InferenceSession,
    readonly fr: Tokenizer,
    readonly en: Tokenizer,
  ) {}

  static async load(base: string): Promise<Translator> {
    const json = async (f: string) => (await fetch(base + f)).json() as Promise<VocabFile>
    const [enc, dec, fr, en] = await Promise.all([
      ort.InferenceSession.create(base + 'encoder.onnx'),
      ort.InferenceSession.create(base + 'decoder.onnx'),
      json('fr_vocab.json'),
      json('en_vocab.json'),
    ])
    return new Translator(enc, dec, new Tokenizer(fr), new Tokenizer(en))
  }

  async encode(text: string): Promise<EncodedSource> {
    const t0 = performance.now()
    const ids = [BOS, ...this.fr.encode(text), EOS]
    const srcT = ids64(ids)
    const o = await this.enc.run({ src: srcT })
    const S = ids.length
    const tok = toMatrix(o.tok_embed.data as Float32Array, S, 128)
    const emb = toMatrix(o.embed.data as Float32Array, S, 128)
    return {
      text, ids, labels: ids.map((i) => this.fr.label(i)),
      tokEmbed: tok, embed: emb, posEnc: emb.map((row, r) => row.map((v, c) => v - tok[r][c])),
      hidden: toLayers(o.enc_hidden), attn: toAttn(o.enc_attn), scores: toAttn(o.enc_scores),
      ms: performance.now() - t0, srcT, memT: o.memory,
    }
  }

  /** One decoder forward pass. `prefix` = English tokens generated so far (without <bos>). */
  async forward(src: EncodedSource, prefix: number[]): Promise<DecoderPass> {
    const t0 = performance.now()
    const inputIds = [BOS, ...prefix]
    const o = await this.dec.run({ tgt: ids64(inputIds), memory: src.memT, src: src.srcT })
    const T = inputIds.length
    return {
      inputIds, inputLabels: inputIds.map((i) => this.en.label(i)),
      logp: o.log_probs.data as Float32Array,
      embed: toMatrix(o.dec_embed.data as Float32Array, T, 128),
      hidden: toLayers(o.dec_hidden),
      selfAttn: toAttn(o.self_attn), selfScores: toAttn(o.self_scores),
      crossAttn: toAttn(o.cross_attn), crossScores: toAttn(o.cross_scores),
      ms: performance.now() - t0,
    }
  }

  /** Top-k tokens (never <bos>/<pad>) with probabilities from softmax(logp / T), renormalised over the k. */
  candidates(logp: Float32Array, k: number, temperature = 1, renormalise = false): Candidate[] {
    const idx: number[] = []
    for (let i = 0; i < logp.length; i++) {
      if (i === BOS || i === PAD) continue
      if (idx.length < k) { idx.push(i); idx.sort((a, b) => logp[b] - logp[a]); continue }
      if (logp[i] > logp[idx[k - 1]]) { idx[k - 1] = i; idx.sort((a, b) => logp[b] - logp[a]) }
    }
    const t = Math.max(temperature, 1e-4)
    const w = idx.map((i) => Math.exp((logp[i] - logp[idx[0]]) / t))
    let z = 1
    if (renormalise) z = w.reduce((a, b) => a + b, 0)
    else {
      // full-vocabulary normaliser at this temperature
      z = 0
      for (let i = 0; i < logp.length; i++) if (i !== BOS && i !== PAD) z += Math.exp((logp[i] - logp[idx[0]]) / t)
    }
    return idx.map((id, j) => ({ id, label: this.en.label(id), p: w[j] / z }))
  }

  /** Sample one token from the top-k at a temperature. Returns the candidate list and the index picked. */
  sample(logp: Float32Array, temperature: number, topK: number, rand = Math.random) {
    const cands = this.candidates(logp, topK, temperature, true)
    let r = rand(), pick = 0
    for (; pick < cands.length - 1; pick++) { r -= cands[pick].p; if (r <= 0) break }
    return { cands, pick }
  }

  /** Advance every unfinished beam by one token; keep the best `width` of all candidates. */
  async beamStep(src: EncodedSource, beams: Hyp[], width = 3): Promise<BeamStep> {
    const passes: (DecoderPass | null)[] = []
    const cands: BeamCandidate[] = []
    for (const [bi, b] of beams.entries()) {
      if (isDone(b.ids)) {
        passes.push(null)
        cands.push({ ...b, parent: bi, token: -1, score: beamScore(b), kept: false, done: true })
        continue
      }
      const pass = await this.forward(src, b.ids)
      passes.push(pass)
      for (const c of this.candidates(pass.logp, width)) {
        const h = { ids: [...b.ids, c.id], logp: b.logp + pass.logp[c.id] }
        cands.push({ ...h, parent: bi, token: c.id, score: beamScore(h), kept: false, done: isDone(h.ids) })
      }
    }
    cands.sort((a, b) => b.score - a.score)
    cands.slice(0, width).forEach((c) => (c.kept = true))
    return { before: beams, passes, candidates: cands, after: cands.slice(0, width).map(({ ids, logp }) => ({ ids, logp })) }
  }

  /** Full translation (used by the tests to check the browser matches PyTorch). */
  async translate(text: string, method: 'greedy' | 'beam', width = 3): Promise<{ text: string; ids: number[] }> {
    const src = await this.encode(text)
    if (method === 'greedy') {
      const ids: number[] = []
      while (!isDone(ids)) ids.push(this.candidates((await this.forward(src, ids)).logp, 1)[0].id)
      return { text: this.en.decode(ids), ids }
    }
    let beams: Hyp[] = [{ ids: [], logp: 0 }]
    while (!beams.every((b) => isDone(b.ids))) beams = (await this.beamStep(src, beams, width)).after
    return { text: this.en.decode(beams[0].ids), ids: beams[0].ids }
  }
}
