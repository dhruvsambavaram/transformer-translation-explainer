<script lang="ts">
  // "Click _chien, follow it across layers": one French token's vector, attention and neighbours
  // at the embedding and after each encoder layer.
  import Heatmap from './Heatmap.svelte'
  import VectorGrid from './VectorGrid.svelte'
  import { diverging } from './colors'
  import { attnRows, journey, topK } from './inspect'
  import type { EncodedSource } from './translator'

  interface Props { src: EncodedSource; index: number; onpick: (i: number) => void }
  let { src, index, onpick }: Props = $props()

  const stages = $derived(journey(src, index))
  const tok = $derived(src.labels[index])
  const layers = $derived(src.attn.map((_, l) => attnRows(src, l, index)))
  const pct = (v: number) => (v * 100).toFixed(0) + '%'
  const special = (l: string) => l.startsWith('<')

  function onkey(e: KeyboardEvent) {
    const t = e.target as HTMLElement
    if (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA') return
    if (e.key === 'ArrowRight' && index < src.labels.length - 1) { onpick(index + 1); e.preventDefault() }
    if (e.key === 'ArrowLeft' && index > 0) { onpick(index - 1); e.preventDefault() }
  }
</script>

<svelte:window onkeydown={onkey} />

<div class="inspector">
  <div class="head-row">
    <h3>Following <span class="mono big">{tok}</span> through the encoder</h3>
    <div class="picker" role="group" aria-label="Pick a French token">
      {#each src.labels as l, i}
        <button class:on={i === index} onclick={() => onpick(i)}>{l}</button>
      {/each}
      <span class="keys">← → to step</span>
    </div>
  </div>
  <p class="note">The same token ID always starts from the same embedding row. Each encoder layer then mixes in the rest of the sentence,
    so by the end <span class="mono">{tok}</span>'s vector says something about <i>this</i> sentence, not just the word.</p>

  <!-- ① the vector at each stage -->
  <h4>① Its 128 numbers at each stage</h4>
  <div class="vec-row">
    <div class="vecs"><VectorGrid rows={stages.map((s) => s.vec.map((x) => x / s.rms))} labels={stages.map((s) => s.name)} scale={2} /></div>
    <table class="beams stats">
      <thead><tr><th>Stage</th><th class="numc">‖x‖</th><th class="numc" title="cosine similarity with the previous stage">cos to prev</th><th class="numc" title="cosine similarity with the starting vector (embedding + position)">cos to embed</th></tr></thead>
      <tbody>
        {#each stages as s}
          <tr><td>{s.name}</td><td class="numc">{s.norm.toFixed(1)}</td>
            <td class="numc">{s.cosPrev === null ? '·' : s.cosPrev.toFixed(2)}</td>
            <td class="numc">{s.cosStart === null ? '·' : s.cosStart.toFixed(2)}</td></tr>
        {/each}
      </tbody>
    </table>
  </div>
  <p class="legend-note"><i class="sw neg"></i>negative <i class="sw zero"></i>≈ 0 <i class="sw pos"></i>positive ·
    each row is divided by its own RMS so the stages share one colour scale.<br />
    <b>cos</b> = 1 means the vector points the same way. ‖x‖ falls from the embedding (scaled by √128) to ≈ √128 ≈ 11.3 because every layer ends in a LayerNorm,
    so compare directions, not lengths.</p>

  <!-- ② attention -->
  <h4>② Who it listens to (its row of self-attention)</h4>
  <div class="two">
    {#each layers as rows, l}
      {@const best = topK(rows[0], 2, index)}
      <div>
        <h5>Encoder layer {l + 1}</h5>
        <Heatmap matrix={rows} rowLabels={['mean', 'head 1', 'head 2', 'head 3', 'head 4']} colLabels={src.labels}
                 activeCol={index} maxCell={24} />
        <p class="readout">Mean of 4 heads: itself {pct(rows[0][index])} · others: <b class="mono">{src.labels[best[0]]}</b> {pct(rows[0][best[0]])}{#if best[1] !== undefined}, <b class="mono">{src.labels[best[1]]}</b> {pct(rows[0][best[1]])}{/if}</p>
      </div>
    {/each}
  </div>

  <!-- ③ neighbours -->
  <h4>③ Who it resembles (cosine similarity with every token in the sentence)</h4>
  <Heatmap matrix={stages.map((s) => s.cosAll)} rowLabels={stages.map((s) => s.name)} colLabels={src.labels}
           activeCol={index} color={(v) => diverging(v)} format={(v) => v.toFixed(2)} valueName="cosine" maxCell={24} />
  <ul class="readout nbrs">
    {#each stages as s}
      {@const nb = topK(s.cosAll.map((v, j) => (special(src.labels[j]) ? -Infinity : v)), 2, index)}
      <li><b>{s.name}</b>: closest {#each nb as j, k}{k ? ', ' : ''}<span class="mono">{src.labels[j]}</span> {s.cosAll[j].toFixed(2)}{/each}</li>
    {/each}
  </ul>
</div>

<style>
  .head-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  h3 { margin: 0; font-size: 16px; }
  h4 { font-size: 13px; color: var(--text-primary); margin: 16px 0 6px; font-weight: 700; }
  h5 { font-size: 12px; color: var(--text-secondary); margin: 4px 0; font-weight: 600; }
  .mono { font-family: var(--mono); }
  .big { color: var(--violet); font-size: 18px; }
  .picker { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .picker button { font: 12px var(--mono); border: 1px solid var(--border); background: var(--surface-2); border-radius: 7px; padding: 2px 8px; }
  .picker button.on { background: var(--violet); color: white; border-color: var(--violet); }
  .keys { font-size: 11px; color: var(--text-secondary); margin-left: 6px; }
  .vec-row { display: grid; grid-template-columns: minmax(320px, 1fr) auto; gap: 18px; align-items: center; }
  .stats { width: auto; }
  .readout { font-size: 13px; color: var(--text-secondary); margin: 6px 0 0; }
  .readout b, .nbrs .mono { color: var(--text-primary); }
  .nbrs { padding-left: 18px; }
</style>
