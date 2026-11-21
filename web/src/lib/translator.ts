// Runs the exported encoder / decoder ONNX graphs with ONNX Runtime Web and records
// everything the explainer shows: tokens, embeddings, attention maps, next-token
// probabilities and (for beam search) the beams kept at every step.
import * as ort from 'onnxruntime-web/wasm'
import { BOS, EOS, PAD, Tokenizer, type VocabFile } from './tokenizer'

export type Matrix = number[][]
/** [layer][head][query][key] */
export type Attn = Matrix[][]

export interface Candidate { id: number; label: string; p: number }
export interface Beam { ids: number[]; text: string; logp: number; score: number; done: boolean }
export interface Step {
  /** decoder input token at this position (BOS for the first step) */
  inputId: number
  chosen: Candidate
  top: Candidate[]
  beams?: Beam[]
}

export interface Translation {
  method: 'greedy' | 'beam'
  source: string
  srcIds: number[]
  srcLabels: string[]
  outIds: number[]
  outLabels: string[]
  text: string
  tokEmbed: Matrix // [S][128] token embedding * sqrt(d)
  posEnc: Matrix // [S][128] sinusoidal position encoding
  embed: Matrix // [S][128] encoder input = token + position
  encAttn: Attn // [2][4][S][S]
  selfAttn: Attn // [2][4][T][T]
  crossAttn: Attn // [2][4][T][S]
  steps: Step[]
  ms: number
}

const MAX_LEN = 64
const ALPHA = 0.6

function toMatrix(data: Float32Array, rows: number, cols: number, offset = 0): Matrix {
  const m: Matrix = []
  for (let r = 0; r < rows; r++) m.push(Array.from(data.subarray(offset + r * cols, offset + (r + 1) * cols)))
  return m
}

function toAttn(t: ort.Tensor): Attn {
  const [L, , H, A, B] = t.dims as number[]
  const d = t.data as Float32Array
  return Array.from({ length: L }, (_, l) =>
    Array.from({ length: H }, (_, h) => toMatrix(d, A, B, (l * H + h) * A * B)))
}

const ids64 = (ids: number[]) => new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length])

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

  private async encode(srcIds: number[]) {
    const src = ids64(srcIds)
    const out = await this.enc.run({ src })
    return { src, out }
  }

  private async step(src: ort.Tensor, memory: ort.Tensor, tgt: number[]) {
    const out = await this.dec.run({ tgt: ids64(tgt), memory, src })
    return { logp: out.log_probs.data as Float32Array, out }
  }

  private topK(logp: Float32Array, k: number): Candidate[] {
    const idx: number[] = []
    for (let i = 0; i < logp.length; i++) {
      if (i === BOS || i === PAD) continue
      if (idx.length < k) { idx.push(i); idx.sort((a, b) => logp[b] - logp[a]); continue }
      if (logp[i] > logp[idx[k - 1]]) { idx[k - 1] = i; idx.sort((a, b) => logp[b] - logp[a]) }
    }
    return idx.map((id) => ({ id, label: this.en.label(id), p: Math.exp(logp[id]) }))
  }

  async translate(text: string, method: 'greedy' | 'beam', beamWidth = 3): Promise<Translation> {
    const t0 = performance.now()
    const srcIds = [BOS, ...this.fr.encode(text), EOS]
    const { src, out: encOut } = await this.encode(srcIds)
    const memory = encOut.memory

    let outIds: number[]
    let beamHistory: Beam[][] | undefined
    if (method === 'greedy') {
      outIds = []
      const prefix = [BOS]
      for (let i = 0; i < MAX_LEN; i++) {
        const { logp } = await this.step(src, memory, prefix)
        const best = this.topK(logp, 1)[0].id
        outIds.push(best)
        prefix.push(best)
        if (best === EOS) break
      }
    } else {
      ;({ outIds, history: beamHistory } = await this.beam(src, memory, beamWidth))
    }

    // Replay the chosen output once more to record per-step probabilities and attention.
    const input = [BOS, ...outIds.slice(0, -1)]
    const steps: Step[] = []
    let last: ort.InferenceSession.OnnxValueMapType | undefined
    for (let k = 1; k <= input.length; k++) {
      const { logp, out } = await this.step(src, memory, input.slice(0, k))
      const chosenId = outIds[k - 1]
      steps.push({
        inputId: input[k - 1],
        chosen: { id: chosenId, label: this.en.label(chosenId), p: Math.exp(logp[chosenId]) },
        top: this.topK(logp, 8),
        beams: beamHistory?.[k - 1],
      })
      last = out
    }

    const S = srcIds.length
    const tok = toMatrix(encOut.tok_embed.data as Float32Array, S, 128)
    const emb = toMatrix(encOut.embed.data as Float32Array, S, 128)
    return {
      method, source: text, srcIds,
      srcLabels: srcIds.map((i) => this.fr.label(i)),
      outIds,
      outLabels: outIds.map((i) => this.en.label(i)),
      text: this.en.decode(outIds),
      tokEmbed: tok,
      posEnc: emb.map((row, r) => row.map((v, c) => v - tok[r][c])),
      embed: emb,
      encAttn: toAttn(encOut.enc_attn),
      selfAttn: toAttn(last!.self_attn),
      crossAttn: toAttn(last!.cross_attn),
      steps,
      ms: performance.now() - t0,
    }
  }

  /** Beam search scored by sum(log p) / L**0.6 (L = generated tokens incl. EOS). */
  private async beam(src: ort.Tensor, memory: ort.Tensor, width: number) {
    const norm = (b: { ids: number[]; logp: number }) => b.logp / Math.pow(b.ids.length, ALPHA)
    let beams: { ids: number[]; logp: number }[] = [{ ids: [], logp: 0 }]
    const history: Beam[][] = []
    for (let t = 0; t < MAX_LEN; t++) {
      const done = beams.filter((b) => b.ids.at(-1) === EOS)
      const alive = beams.filter((b) => b.ids.at(-1) !== EOS)
      if (!alive.length) break
      const cands = [...done]
      for (const b of alive) {
        const { logp } = await this.step(src, memory, [BOS, ...b.ids])
        for (const c of this.topK(logp, width)) cands.push({ ids: [...b.ids, c.id], logp: b.logp + logp[c.id] })
      }
      cands.sort((a, b) => norm(b) - norm(a))
      beams = cands.slice(0, width)
      history.push(beams.map((b) => ({
        ids: b.ids, text: this.en.decode(b.ids), logp: b.logp, score: norm(b), done: b.ids.at(-1) === EOS,
      })))
    }
    return { outIds: beams[0].ids, history }
  }
}
