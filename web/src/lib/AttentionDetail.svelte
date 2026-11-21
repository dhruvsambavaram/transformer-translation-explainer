<script lang="ts">
  import Heatmap from './Heatmap.svelte'
  import { diverging } from './colors'
  import type { Attn } from './translator'

  interface Props {
    title: string
    weights: Attn
    scores: Attn
    layer: number
    rowLabels: string[]
    colLabels: string[]
    causal?: boolean
    activeRow?: number | null
    note: string
  }
  let { title, weights, scores, layer, rowLabels, colLabels, causal = false, activeRow = null, note }: Props = $props()
  let head = $state(0)
  let hover = $state<{ r: number; c: number } | null>(null)
  const W = $derived(weights[layer][head])
  const Sc = $derived(scores[layer][head])
  const maxAbs = $derived(Math.max(1e-6, ...Sc.flat().map(Math.abs)))
  const masked = (r: number, c: number) => causal && c > r
</script>

<div class="detail">
  <div class="head-row">
    <h3>{title}</h3>
    <div class="tabs">
      {#each [0, 1, 2, 3] as h}<button class:on={head === h} onclick={() => (head = h)}>head {h + 1}</button>{/each}
    </div>
  </div>
  <p class="note">{note}</p>

  <div class="pipeline">
    <span class="op">x · W<sub>Q</sub> = <b>Q</b></span>
    <span class="op">x · W<sub>K</sub> = <b>K</b></span>
    <span class="op">x · W<sub>V</sub> = <b>V</b></span>
    <span class="arrow">→</span>
    <span class="op strong">Q·Kᵀ / √32</span><span class="arrow">→</span>
    <span class="op">{causal ? 'causal + padding mask' : 'padding mask'}</span><span class="arrow">→</span>
    <span class="op strong">softmax</span><span class="arrow">→</span>
    <span class="op">× V → 32 numbers per token</span>
  </div>

  <div class="maps">
    <div>
      <h4>① Raw scores Q·Kᵀ/√32</h4>
      <Heatmap matrix={Sc} {rowLabels} {colLabels} isMasked={masked} {activeRow}
               color={(v) => diverging(v / maxAbs)} format={(v) => v.toFixed(2)} valueName="score"
               onhover={(r, c) => (hover = r === null || c === null ? null : { r, c })} maxCell={22} />
    </div>
    <div>
      <h4>② After softmax: attention weights (rows sum to 100%)</h4>
      <Heatmap matrix={W} {rowLabels} {colLabels} isMasked={masked} {activeRow}
               onhover={(r, c) => (hover = r === null || c === null ? null : { r, c })} maxCell={22} />
    </div>
  </div>
  <p class="readout">
    {#if hover && !masked(hover.r, hover.c)}
      <b class="mono">{rowLabels[hover.r]}</b> looks at <b class="mono">{colLabels[hover.c]}</b>:
      score <b>{Sc[hover.r][hover.c].toFixed(2)}</b> → softmax → <b>{(W[hover.r][hover.c] * 100).toFixed(1)}%</b> of its attention
    {:else if hover}
      <b class="mono">{rowLabels[hover.r]}</b> cannot look at <b class="mono">{colLabels[hover.c]}</b>: it is in the future (masked to −∞ before softmax)
    {:else}
      Hover a cell to follow one score through the softmax.
    {/if}
  </p>
</div>

<style>
  .head-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  h3 { margin: 0; font-size: 16px; text-transform: none; letter-spacing: 0; color: var(--text-primary); }
  h4 { font-size: 12px; color: var(--text-secondary); margin: 6px 0; font-weight: 600; }
  .note { color: var(--text-secondary); margin: 4px 0 10px; max-width: 900px; }
  .tabs { display: flex; gap: 4px; }
  .tabs button { border: 1px solid var(--border); background: var(--bg); color: var(--text-primary); border-radius: 7px; padding: 2px 10px; font-size: 12px; }
  .tabs button.on { background: var(--text-primary); color: var(--surface-1); }
  .pipeline { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 12px; margin-bottom: 10px; }
  .op { border: 1px solid var(--border); border-radius: 6px; padding: 2px 8px; background: var(--bg); font-family: var(--mono); }
  .op.strong { border-color: var(--series-1); }
  .arrow { color: var(--text-secondary); }
  .maps { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
  .readout { font-size: 13px; color: var(--text-secondary); min-height: 20px; margin: 8px 0 0; }
  .mono { font-family: var(--mono); color: var(--text-primary); }
</style>
