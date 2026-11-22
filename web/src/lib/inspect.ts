// Token inspector math: follow one French token's vector through the encoder.
import type { EncodedSource, Matrix } from './translator'

export const norm = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0))
export function cosine(a: number[], b: number[]): number {
  let dot = 0
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i]
  return dot / Math.max(1e-9, norm(a) * norm(b))
}

export interface Stage {
  name: string
  vec: number[]
  norm: number
  /** cosine similarity with the same token's vector at the previous stage (null for the first) */
  cosPrev: number | null
  /** cosine similarity with the same token's starting vector (embedding + position); null for the first */
  cosStart: number | null
  /** root-mean-square of the 128 values, used to draw every stage on the same colour scale */
  rms: number
  /** cosine similarity with every token of the sentence at this stage */
  cosAll: number[]
}

/** The stages a French token passes through: embedding + position, then the output of each encoder layer. */
export function stagesOf(src: EncodedSource): { name: string; rows: Matrix }[] {
  return [{ name: 'Embed + pos', rows: src.embed }, ...src.hidden.map((rows, l) => ({ name: `Enc layer ${l + 1}`, rows }))]
}

export function journey(src: EncodedSource, i: number): Stage[] {
  const out: Stage[] = []
  for (const { name, rows } of stagesOf(src)) {
    const vec = rows[i]
    const prev = out.at(-1)?.vec
    const start = out[0]?.vec
    out.push({
      name, vec, norm: norm(vec),
      cosPrev: prev ? cosine(vec, prev) : null,
      cosStart: start ? cosine(vec, start) : null,
      rms: norm(vec) / Math.sqrt(vec.length),
      cosAll: rows.map((r) => cosine(vec, r)),
    })
  }
  return out
}

/** Row `i` of each head's attention in layer `l`, plus the mean over heads first: [mean, h1..hH][S]. */
export function attnRows(src: EncodedSource, l: number, i: number): Matrix {
  const heads = src.attn[l].map((h) => h[i])
  const mean = heads[0].map((_, c) => heads.reduce((s, h) => s + h[c], 0) / heads.length)
  return [mean, ...heads]
}

/** Indices of the `k` largest values, excluding `skip`. */
export function topK(v: number[], k: number, skip = -1): number[] {
  return v.map((x, j) => [x, j] as const).filter(([, j]) => j !== skip).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, j]) => j)
}
