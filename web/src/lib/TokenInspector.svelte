<script lang="ts">
  // "Click a French token, follow it through the encoder": what changed, who it read, who it now resembles,
  // with plain-language takeaways calibrated against the whole model (STATS).
  import Heatmap from './Heatmap.svelte'
  import VectorGrid from './VectorGrid.svelte'
  import { diverging } from './colors'
  import { STATS, attnRows, journey, takeaways } from './inspect'
  import type { EncodedSource } from './translator'

  interface Props { src: EncodedSource; index: number; onpick: (i: number) => void; onclose: () => void }
  let { src, index, onpick, onclose }: Props = $props()

  const stages = $derived(journey(src, index))
  const tk = $derived(takeaways(src, index))
  const tok = $derived(src.labels[index])
  const L = $derived(src.labels)
  const layers = $derived(src.attn.map((_, l) => attnRows(src, l, index)))
  const pct = (v: number) => (v * 100).toFixed(0) + '%'
  const COS_SCALE = 0.4 // other-token cosines rarely exceed this (p99 = 0.35), so it keeps differences visible

  function onkey(e: KeyboardEvent) {
    const t = e.target as HTMLElement
    if (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA') return
    if (e.key === 'ArrowRight' && index < L.length - 1) { onpick(index + 1); e.preventDefault() }
    if (e.key === 'ArrowLeft' && index > 0) { onpick(index - 1); e.preventDefault() }
    if (e.key === 'Escape') onclose()
  }
</script>

<svelte:window onkeydown={onkey} />

<section class="inspector" id="inspector" aria-label="Token inspector">
  <div class="head-row">
    <h3>Following <span class="mono big">{tok}</span> through the encoder</h3>
    <div class="picker" role="group" aria-label="Pick a French token">
      {#each L as l, i}<button class:on={i === index} onclick={() => onpick(i)}>{l}</button>{/each}
      <span class="keys">← → step · Esc close</span>
      <button class="close" onclick={onclose} aria-label="Close inspector">✕</button>
    </div>
  </div>

  <!-- ───── takeaways ───── -->
  <ol class="takeaways">
    <li>
      <b>{tk.identity.verdict === 'barely changed' ? `Still ${tok}, barely changed.` : tk.identity.verdict === 'itself, plus context' ? `Still recognisably ${tok}, with context mixed in.` : `${tok} has been heavily rewritten by its context.`}</b>
      Its final vector keeps a cosine of <b>{tk.identity.cos.toFixed(2)}</b> with where it started (1 = unchanged, 0 = unrelated).
      The start is just a lookup (<span class="mono">{tok}</span>'s embedding row, plus a pattern for its position), so it knows nothing about the other words.
      Everything that changed came from <i>this</i> sentence. <a href="#ti-vec">①</a>
    </li>
    <li>
      {#if tk.l1.sharp}
        <b>Layer 1 copies; it doesn't blend.</b> Each of the 4 heads puts ~100% of its attention on a single token:
        {#each tk.l1.picks as p, k}{k ? ', ' : ''}<span class="mono">{L[p.target]}</span>{/each}.
        That's typical here ({pct(STATS.l1SharpShare)} of layer-1 rows look like this), and which token each head grabs changes from sentence to sentence,
        so read layer 1 as <i>routing</i> (gathering a few raw ingredients), not as a judgement about meaning.
      {:else}
        <b>Layer 1 is unusually spread out for this token.</b> Normally {pct(STATS.l1SharpShare)} of layer-1 rows put nearly all their attention on one token.
      {/if}
      <a href="#ti-attn">②</a>
    </li>
    <li>
      <b>Layer 2 is where it reads the sentence.</b> Attention is spread out, and the words it reads most are
      {#each tk.l2.top as t, k}{k ? ' and ' : ''}<span class="mono">{L[t.j]}</span> ({pct(t.w)}){/each}.
      {pct(tk.l2.parked)} goes to <span class="mono">&lt;bos&gt;</span> / <span class="mono">.</span> / <span class="mono">&lt;eos&gt;</span>.
      These act as a "nothing useful here" slot ({tk.l2.parked > STATS.l2Parked * 1.5 ? 'more than' : tk.l2.parked < STATS.l2Parked / 1.5 ? 'less than' : 'close to'} the {pct(STATS.l2Parked)} average), so don't read meaning into them. <a href="#ti-attn">②</a>
    </li>
    {#if tk.nearest}
      {@const n = tk.nearest}
      <li>
        <b>It ends up most similar to <span class="mono">{L[n.j]}</span></b>:
        {#each n.path as v, k}{k ? ' → ' : ''}{v.toFixed(2)}{/each} across the stages.
        {#if n.rank === 'unremarkable'}
          That's an ordinary value for this model (two different tokens typically score {STATS.cosMedian.toFixed(2)}, the top 10% score above {STATS.cosP90}),
          so <span class="mono">{tok}</span> hasn't become strongly tied to any one word.
        {:else}
          That's {n.rank}: two different tokens typically score {STATS.cosMedian.toFixed(2)}, and only 10% score above {STATS.cosP90}.
          When two words grow similar, they carry shared context. Often they're words that belong together (an adjective and its noun, a verb and its subject).
          One sentence can't tell you which, so try another sentence with the same words.
        {/if}
        <a href="#ti-sim">③</a>
      </li>
    {/if}
  </ol>

  <!-- ───── evidence ───── -->
  <h4 id="ti-vec">① Its 128 numbers at each stage</h4>
  <div class="vec-row">
    <div><VectorGrid rows={stages.map((s) => s.vec.map((x) => x / s.rms))} labels={stages.map((s) => s.name)} scale={2} /></div>
    <table class="beams stats">
      <thead><tr><th>Stage</th><th class="numc" title="cosine similarity with the previous stage">cos to prev</th><th class="numc" title="cosine similarity with the starting vector">cos to start</th></tr></thead>
      <tbody>
        {#each stages as s}
          <tr><td>{s.name}</td><td class="numc">{s.cosPrev === null ? '·' : s.cosPrev.toFixed(2)}</td><td class="numc">{s.cosStart === null ? '1.00' : s.cosStart.toFixed(2)}</td></tr>
        {/each}
      </tbody>
    </table>
  </div>
  <p class="legend-note"><i class="sw neg"></i>negative <i class="sw zero"></i>≈ 0 <i class="sw pos"></i>positive ·
    Each row is divided by its own RMS. The raw length drops from {stages[0].norm.toFixed(0)} to ≈{stages.at(-1)!.norm.toFixed(0)}, but only because every layer ends in a LayerNorm, so compare patterns, not brightness.</p>

  <h4 id="ti-attn">② Who it reads: its row of self-attention</h4>
  <div class="two">
    {#each layers as rows, l}
      <div>
        <h5>Encoder layer {l + 1} {l === 0 && tk.l1.sharp ? '· one token per head' : l === layers.length - 1 ? '· spread out' : ''}</h5>
        <Heatmap matrix={rows} rowLabels={['mean', 'head 1', 'head 2', 'head 3', 'head 4']} colLabels={L} activeCol={index} maxCell={24} />
      </div>
    {/each}
  </div>

  <h4 id="ti-sim">③ Who it resembles: cosine with every other token, at each stage</h4>
  <Heatmap matrix={stages.map((s) => s.cosAll)} rowLabels={stages.map((s) => s.name)} colLabels={L}
           activeCol={index} isMasked={(_, c) => c === index}
           color={(v) => diverging(v / COS_SCALE)} format={(v) => v.toFixed(2)} valueName="cosine" maxCell={24} />
  <p class="legend-note">Colour runs from −{COS_SCALE} to +{COS_SCALE}. The token itself is greyed out (it's always 1).
    Reference: different tokens score {STATS.cosMedian.toFixed(2)} typically, {STATS.cosP90} at the 90th percentile and {STATS.cosP99} at the 99th
    ({STATS.sentences} example sentences, <span class="mono">scripts/encoder_stats.py</span>).</p>
</section>

<style>
  .inspector { border: 1px solid var(--violet); box-shadow: 0 0 0 3px rgb(98 80 214 / 0.12); border-radius: 16px; padding: 14px 18px; margin: 14px 0; background: white; scroll-margin-top: 60px; }
  .head-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  h3 { margin: 0; font-size: 16px; }
  h4 { font-size: 13px; color: var(--text-primary); margin: 18px 0 6px; font-weight: 700; scroll-margin-top: 60px; }
  h5 { font-size: 12px; color: var(--text-secondary); margin: 4px 0; font-weight: 600; }
  .mono { font-family: var(--mono); }
  .big { color: var(--violet); font-size: 18px; }
  .picker { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .picker button { font: 12px var(--mono); border: 1px solid var(--border); background: var(--surface-2); border-radius: 7px; padding: 2px 8px; }
  .picker button.on { background: var(--violet); color: white; border-color: var(--violet); }
  .picker .close { font-family: var(--sans); margin-left: 4px; }
  .keys { font-size: 11px; color: var(--text-secondary); margin-left: 6px; }
  .takeaways { margin: 12px 0 4px; padding: 10px 14px 10px 34px; background: #f6f4fe; border-radius: 12px; display: grid; gap: 8px; max-width: 1050px; }
  .takeaways li { font-size: 14px; line-height: 1.5; color: var(--text-secondary); }
  .takeaways b { color: var(--text-primary); }
  .takeaways a { color: var(--violet); text-decoration: none; font-size: 12px; }
  .vec-row { display: grid; grid-template-columns: minmax(320px, 1fr) auto; gap: 18px; align-items: center; }
  .stats { width: auto; }
</style>
