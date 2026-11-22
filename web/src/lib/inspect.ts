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

/** The two models the demo can run. Same architecture and tokenizers; only the embedding table's starting size differs. */
export type ModelId = 'original' | 'fixed'
export const MODELS: Record<ModelId, { label: string; dir: string; blurb: string }> = {
  original: { label: 'Original (BLEU 28)', dir: 'model/', blurb: 'embedding table starts at std 1 (PyTorch default)' },
  fixed: { label: 'Fixed init (BLEU 46)', dir: 'model-fixed/', blurb: 'embedding table starts at std 1/√128 (as in the original paper\'s code)' },
}

export interface Stats {
  sentences: number
  /** what goes INTO each encoder layer: layer 1 gets embedding×√128 + position, layer 2 gets a LayerNorm output */
  inputLen: number[]
  /** spread (std) of the raw attention scores Q·Kᵀ/√32 */
  scoreStd: number[]
  /** head rows with one weight > 0.9 (trained) */
  sharpShare: number[]
  /** same, at random initialisation (before any training) */
  sharpShareInit: number[]
  /** layer 2: mean share of attention on <bos> / final punctuation / <eos> */
  l2Parked: number
  /** cosine between different tokens after the encoder */
  cosMedian: number
  cosP90: number
  cosP99: number
}

/** Model-wide reference numbers over the 40 example sentences, from scripts/encoder_stats.py [--fixed]. */
export const STATS_BY_MODEL: Record<ModelId, Stats> = {
  original: {
    sentences: 40, inputLen: [125.6, 11.4], scoreStd: [71.1, 1.1], sharpShare: [0.94, 0.01], sharpShareInit: [0.87, 0.0],
    l2Parked: 0.15, cosMedian: 0.03, cosP90: 0.19, cosP99: 0.35,
  },
  fixed: {
    sentences: 40, inputLen: [13.3, 11.3], scoreStd: [1.3, 2.2], sharpShare: [0.0, 0.01], sharpShareInit: [0.0, 0.0],
    l2Parked: 0.10, cosMedian: 0.06, cosP90: 0.36, cosP99: 0.58,
  },
}
export const STATS = STATS_BY_MODEL.original

export const softmax = (v: number[]) => {
  const m = Math.max(...v)
  const e = v.map((x) => Math.exp(x - m))
  const z = e.reduce((a, b) => a + b, 0)
  return e.map((x) => x / z)
}

const STOP = new Set(['un', 'une', 'le', 'la', 'les', 'l', 'des', 'du', 'de', 'd', 'dans', 'sur', 'avec', 'et', 'est', 'sont',
  'en', 'au', 'aux', 'à', 'a', 'son', 'sa', 'ses', 'leur', 'leurs', 'qui', 'que', 'se', 'il', 'elle', 'ils', 'elles', 'pour', 'par'])
/** The first content word: what the inspector opens on after Try (e.g. _chien in "Un chien noir…"). */
export function firstContentWord(labels: string[]): number {
  const i = labels.findIndex((l, j) => !isParking(labels, j) && l.startsWith('_') && l.length > 2 && !STOP.has(l.slice(1).toLowerCase()))
  return i >= 0 ? i : Math.min(1, labels.length - 1)
}

/** <bos>, <eos> and final punctuation: places attention goes when nothing else is useful. */
export const isParking = (labels: string[], j: number) =>
  j === 0 || j === labels.length - 1 || (j === labels.length - 2 && /^_?[.!?]$/.test(labels[j]))

export type Rank = 'unremarkable' | 'notable (top 10%)' | 'very high (top 1%)'
export interface HeadPick { head: number; target: number; weight: number }
export interface Takeaways {
  /** how much of the starting vector survives: cosine with the embedding after the last layer */
  identity: { cos: number; verdict: 'barely changed' | 'itself, plus context' | 'heavily rewritten' }
  /** layer 1: is every head locked onto one token? */
  l1: { sharp: boolean; picks: HeadPick[] }
  /** layer 2: top non-parking tokens and how much went to parking spots */
  l2: { top: { j: number; w: number }[]; parked: number; self: number }
  /** closest other token after the encoder, with its path across stages and a rarity verdict */
  nearest: { j: number; path: number[]; rank: Rank } | null
}

export function takeaways(src: EncodedSource, i: number, stats: Stats = STATS): Takeaways {
  const st = journey(src, i)
  const last = st.at(-1)!
  const cos = last.cosStart ?? 1
  const verdict: Takeaways['identity']['verdict'] = cos > 0.85 ? 'barely changed' : cos > 0.5 ? 'itself, plus context' : 'heavily rewritten'

  const l1rows = attnRows(src, 0, i).slice(1)
  const picks = l1rows.map((r, head) => { const target = r.indexOf(Math.max(...r)); return { head, target, weight: r[target] } })

  const l2 = attnRows(src, src.attn.length - 1, i)[0]
  const parked = l2.reduce((s, w, j) => s + (isParking(src.labels, j) ? w : 0), 0)
  const top = topK(l2.map((w, j) => (isParking(src.labels, j) ? -1 : w)), 2, i).map((j) => ({ j, w: l2[j] }))

  const others = last.cosAll.map((v, j) => (j === i || isParking(src.labels, j) || src.ids[j] === src.ids[i] ? -Infinity : v))
  const j = topK(others, 1)[0]
  const nearest = j === undefined || !isFinite(others[j]) ? null : {
    j, path: st.map((s) => s.cosAll[j]),
    rank: (others[j] >= stats.cosP99 ? 'very high (top 1%)' : others[j] >= stats.cosP90 ? 'notable (top 10%)' : 'unremarkable') as Rank,
  }
  return {
    identity: { cos, verdict },
    l1: { sharp: picks.every((p) => p.weight > 0.9), picks },
    l2: { top, parked, self: l2[i] },
    nearest,
  }
}
