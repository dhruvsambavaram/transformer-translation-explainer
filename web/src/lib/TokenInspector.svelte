<script lang="ts">
  // "Follow one French word through the encoder", told as four stops:
  // start (lookup) → layer 1 (one word per head, and why) → layer 2 (blends the sentence) → result (who it resembles now).
  // Every claim is calibrated against model-wide numbers (STATS_BY_MODEL, from scripts/encoder_stats.py).
  // Stops 2 and 3 tell a different story per model: the original model's layer 1 is one-hot because its
  // input is ≈126 long; the fixed-init model's input is the right size, so it shows the cure instead.
  import Heatmap from './Heatmap.svelte'
  import VectorGrid from './VectorGrid.svelte'
  import { diverging } from './colors'
  import { STATS_BY_MODEL, attnRows, isParking, journey, softmax, takeaways, topK, type ModelId } from './inspect'
  import type { EncodedSource } from './translator'

  interface Props {
    src: EncodedSource; index: number; model?: ModelId; auto?: boolean
    onpick: (i: number) => void; onclose: () => void; onswitch?: (m: ModelId) => void
  }
  let { src, index, model = 'original', auto = false, onpick, onclose, onswitch }: Props = $props()
  const STATS = $derived(STATS_BY_MODEL[model])
  const ORIG = STATS_BY_MODEL.original
  const fixed = $derived(model === 'fixed')

  const stages = $derived(journey(src, index))
  const tk = $derived(takeaways(src, index, STATS))
  const tok = $derived(src.labels[index])
  const word = $derived(tok.replace(/^_/, ''))
  const L = $derived(src.labels)
  const layers = $derived(src.attn.map((_, l) => attnRows(src, l, index)))
  const pct = (v: number) => (v * 100).toFixed(0) + '%'
  const COS_SCALE = $derived(Math.ceil(STATS.cosP99 * 10 + 0.5) / 10) // other-token cosines rarely exceed this (p99)
  // softmax demo factor. Original: shrink layer-1 scores to layer-2 size. Fixed: blow them up to the original model's size.
  const SHRINK = $derived(fixed ? ORIG.scoreStd[0] / STATS.scoreStd[0] : STATS.scoreStd[1] / STATS.scoreStd[0])

  // softmax demo: one layer-1 head's real scores, as-is vs shrunk to layer-2 size
  let demoHead = $state(0)
  $effect(() => { demoHead = Math.max(0, tk.l1.picks.findIndex((p) => p.target !== index)) })
  const demo = $derived.by(() => {
    const scores = src.scores[0][demoHead][index]
    const real = softmax(scores), shrunk = softmax(scores.map((s) => s * SHRINK))
    return { keys: topK(scores, 4), scores, real, shrunk }
  })

  const l2bars = $derived.by(() => {
    const mean = layers[layers.length - 1][0]
    return { top: topK(mean.map((w, j) => (isParking(L, j) ? -1 : w)), 3).map((j) => ({ j, w: mean[j] })), parked: tk.l2.parked }
  })

  // calibration bar for the result stop
  const X0 = -0.1
  const X1 = $derived(Math.max(0.5, Math.ceil(STATS.cosP99 * 10 + 1) / 10))
  const xpos = (v: number) => `${((Math.min(X1, Math.max(X0, v)) - X0) / (X1 - X0)) * 100}%`

  function onkey(e: KeyboardEvent) {
    const t = e.target as HTMLElement
    if (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA') return
    if (e.key === 'ArrowRight' && index < L.length - 1) { onpick(index + 1); e.preventDefault() }
    if (e.key === 'ArrowLeft' && index > 0) { onpick(index - 1); e.preventDefault() }
    if (e.key === 'Escape') onclose()
  }
</script>

<svelte:window onkeydown={onkey} />

{#snippet bar(label: string, w: number, cls = '')}
  <div class={`bar-row ${cls}`}><span class="bar-label mono">{label}</span><span class="bar-track"><span class="bar-fill" style={`width:${Math.max(1, w * 100)}%`}></span></span><span class="bar-val">{pct(w)}</span></div>
{/snippet}

<section class="inspector" id="inspector" aria-label="Token inspector">
  <div class="head-row">
    <div>
      <span class="kicker">🔍 Token inspector</span>
      <h3>Follow <span class="mono big">{tok}</span> through the encoder</h3>
      {#if auto}<p class="auto">We picked <b>{word}</b> for you. Click any French word on the left (or below) to follow it instead.</p>{/if}
    </div>
    <div class="picker" role="group" aria-label="Pick a French token">
      {#each L as l, i}<button class:on={i === index} onclick={() => onpick(i)}>{l}</button>{/each}
      <span class="keys">← → step · Esc close</span>
      <button class="close" onclick={onclose} aria-label="Close inspector">✕</button>
    </div>
  </div>

  <div class="stops">
    <!-- ── stop 1 ── -->
    <article class="stop">
      <span class="step">Start</span>
      <h4>A dictionary lookup</h4>
      <p><span class="mono">{tok}</span> is row <b>#{src.ids[index]}</b> of a 4,000 × 128 table, plus a wave pattern that marks its position (#{index}).
        It's the same row in every sentence, so at this point it knows <b>nothing</b> about its neighbours.</p>
      <VectorGrid rows={[stages[0].vec.map((x) => x / stages[0].rms)]} labels={['128 numbers']} scale={2} />
    </article>

    <!-- ── stop 2 ── -->
    <article class="stop">
      <span class="step">Encoder layer 1</span>
      <h4>{tk.l1.sharp ? 'Grabs exactly one word per head' : 'Spreads its attention'}</h4>
      <div class="picks">
        {#each tk.l1.picks as p}
          <button class="pick" class:on={p.head === demoHead} onclick={() => (demoHead = p.head)}>head {p.head + 1} → <span class="mono">{L[p.target]}</span> <small>{pct(p.weight)}</small></button>
        {/each}
      </div>
      {#if fixed}
        <p><b>Its input is the right size.</b> Vectors going in are ≈{STATS.inputLen[0].toFixed(0)} long, close to layer 2's ≈{STATS.inputLen[1].toFixed(0)},
          because this model's embedding table starts small (std 1/√128). The scores stay small (spread ≈ {STATS.scoreStd[0].toFixed(1)}),
          so softmax blends: {pct(STATS.sharpShare[0])} of rows put more than 90% on one word.
          The original model's input is ≈{ORIG.inputLen[0].toFixed(0)} long, and {pct(ORIG.sharpShare[0])} of its rows do.</p>
        {#if onswitch}<button class="switch" onclick={() => onswitch('original')}>Switch to the original model to see the bug →</button>{/if}
      {:else}
        <p><b>Why so all-or-nothing?</b> Its input vectors are ≈{STATS.inputLen[0].toFixed(0)} long, about {(STATS.inputLen[0] / STATS.inputLen[1]).toFixed(0)}× longer than layer 2's, so the attention scores are huge,
          and softmax over huge scores just picks the biggest. It did this <b>before any training</b> too ({pct(STATS.sharpShareInit[0])} of rows at random init):
          a side effect of the input scale, <i>not</i> something it learned.</p>
        {#if onswitch}<button class="switch" onclick={() => onswitch('fixed')}>See the fix: a smaller starting table →</button>{/if}
      {/if}
      <div class="demo">
        <div class="demo-head">Head {demoHead + 1}'s real scores for <span class="mono">{tok}</span>:</div>
        <div class="demo-cols">
          <div>
            <div class="demo-title">As they are (spread ≈ {STATS.scoreStd[0].toFixed(fixed ? 1 : 0)})</div>
            {#each demo.keys as j}{@render bar(L[j], demo.real[j], fixed ? 'soft' : '')}{/each}
          </div>
          <div>
            {#if fixed}
              <div class="demo-title">Blown up to the original model's size (×{SHRINK.toFixed(0)})</div>
              {#each demo.keys as j}{@render bar(L[j], demo.shrunk[j])}{/each}
            {:else}
              <div class="demo-title">Shrunk to layer-2 size (÷{(1 / SHRINK).toFixed(0)})</div>
              {#each demo.keys as j}{@render bar(L[j], demo.shrunk[j], 'soft')}{/each}
            {/if}
          </div>
        </div>
        <div class="demo-note">Same ranking, very different softmax: big scores → one winner, small scores → a blend.</div>
      </div>
    </article>

    <!-- ── stop 3 ── -->
    <article class="stop">
      <span class="step">Encoder layer 2</span>
      <h4>Blends the whole sentence</h4>
      {#if fixed}
        <p>A second round of mixing. Its input has been through a LayerNorm (length ≈{STATS.inputLen[1].toFixed(0)}), about the same size as layer 1's,
          so here both layers get to blend. <b><span class="mono">{tok}</span> keeps picking up context.</b> Average of its 4 heads:</p>
      {:else}
        <p>Same code as layer 1, but its input has been through a LayerNorm (length ≈{STATS.inputLen[1].toFixed(0)}), so the scores are small and attention spreads out.
          <b>This is where <span class="mono">{tok}</span> picks up context.</b> Average of its 4 heads:</p>
      {/if}
      {#each l2bars.top as t}{@render bar(L[t.j], t.w, 'soft')}{/each}
      {@render bar('<bos> . <eos>', l2bars.parked, 'parked')}
      <p class="small">The last bar is a "nothing useful here" slot (about {pct(STATS.l2Parked)} on average), so don't read meaning into it.</p>
    </article>

    <!-- ── stop 4 ── -->
    <article class="stop result">
      <span class="step">Result</span>
      {#if tk.nearest}
        {@const n = tk.nearest}
        <h4>Now closest to <span class="mono">{L[n.j]}</span></h4>
        <p class="path">cosine {#each n.path as v, k}{k ? ' → ' : ''}<b>{v.toFixed(2)}</b>{/each}</p>
        <div class="scale" aria-label="Where this similarity falls for this model">
          <div class="track">
            <span class="band b90" style={`left:${xpos(STATS.cosP90)}; right:0`}></span>
            <span class="tick" style={`left:${xpos(STATS.cosMedian)}`}><i>typical<br />{STATS.cosMedian.toFixed(2)}</i></span>
            <span class="tick" style={`left:${xpos(STATS.cosP90)}`}><i>top 10%<br />{STATS.cosP90}</i></span>
            <span class="tick" style={`left:${xpos(STATS.cosP99)}`}><i>top 1%<br />{STATS.cosP99}</i></span>
            <span class="marker" style={`left:${xpos(n.path.at(-1)!)}`}></span>
          </div>
        </div>
        <p>{#if n.rank === 'unremarkable'}An ordinary value for this model, so <span class="mono">{tok}</span> hasn't tied itself to any one word.
          {:else}<b>{n.rank === 'very high (top 1%)' ? 'Top 1%' : 'Top 10%'}</b> for this model. Words that grow similar now carry shared context,
            often words that belong together (adjective + noun, verb + subject). One sentence can't say which, so try another sentence with both words.{/if}</p>
      {/if}
      <p class="small">And it's still itself: cosine <b>{tk.identity.cos.toFixed(2)}</b> with where it started (1 = unchanged).</p>
    </article>
  </div>

  <!-- ── raw evidence ── -->
  <details class="raw">
    <summary>Show the raw numbers</summary>
    <h5>Its 128 numbers at each stage (each row ÷ its own RMS)</h5>
    <div class="vec-row">
      <div><VectorGrid rows={stages.map((s) => s.vec.map((x) => x / s.rms))} labels={stages.map((s) => s.name)} scale={2} /></div>
      <table class="beams stats">
        <thead><tr><th>Stage</th><th class="numc">length</th><th class="numc">cos to prev</th><th class="numc">cos to start</th></tr></thead>
        <tbody>
          {#each stages as s}
            <tr><td>{s.name}</td><td class="numc">{s.norm.toFixed(1)}</td><td class="numc">{s.cosPrev === null ? '·' : s.cosPrev.toFixed(2)}</td><td class="numc">{s.cosStart === null ? '1.00' : s.cosStart.toFixed(2)}</td></tr>
          {/each}
        </tbody>
      </table>
    </div>
    <h5>Its row of self-attention, per layer</h5>
    <div class="two">
      {#each layers as rows, l}
        <div><h6>Encoder layer {l + 1}</h6><Heatmap matrix={rows} rowLabels={['mean', 'head 1', 'head 2', 'head 3', 'head 4']} colLabels={L} activeCol={index} maxCell={24} /></div>
      {/each}
    </div>
    <h5>Cosine with every other token, at each stage (colour ±{COS_SCALE}; itself greyed out)</h5>
    <Heatmap matrix={stages.map((s) => s.cosAll)} rowLabels={stages.map((s) => s.name)} colLabels={L}
             activeCol={index} isMasked={(_, c) => c === index}
             color={(v) => diverging(v / COS_SCALE)} format={(v) => v.toFixed(2)} valueName="cosine" maxCell={24} />
    <p class="small">Reference numbers come from {STATS.sentences} example sentences: <span class="mono">python scripts/encoder_stats.py{fixed ? ' --fixed' : ''}</span>.</p>
  </details>
</section>

<style>
  .inspector { border: 1px solid var(--violet); box-shadow: 0 0 0 3px rgb(98 80 214 / 0.12); border-radius: 16px; padding: 14px 18px; margin: 14px 0; background: white; scroll-margin-top: 60px; }
  .head-row { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 8px; }
  .kicker { font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--violet); }
  h3 { margin: 2px 0 0; font-size: 18px; }
  .auto { margin: 4px 0 0; font-size: 13px; color: var(--text-secondary); }
  .mono { font-family: var(--mono); }
  .big { color: var(--violet); font-size: 20px; }
  .picker { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
  .picker button { font: 12px var(--mono); border: 1px solid var(--border); background: var(--surface-2); border-radius: 7px; padding: 2px 8px; }
  .picker button.on { background: var(--violet); color: white; border-color: var(--violet); }
  .picker .close { font-family: var(--sans); margin-left: 4px; }
  .keys { font-size: 11px; color: var(--text-secondary); margin-left: 6px; }

  .stops { display: grid; grid-template-columns: repeat(4, minmax(250px, 1fr)); gap: 0; margin-top: 14px; overflow-x: auto; }
  .stop { position: relative; padding: 12px 16px 14px; border-left: 1px solid var(--border); font-size: 13px; color: var(--text-secondary); }
  .stop:first-child { border-left: none; padding-left: 0; }
  .stop:not(:last-child)::after { content: '→'; position: absolute; right: -9px; top: 8px; color: var(--violet); font-weight: 700; background: white; }
  .stop p { margin: 6px 0; line-height: 1.5; }
  .stop b { color: var(--text-primary); }
  .step { font-size: 10px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--violet); }
  h4 { margin: 2px 0 6px; font-size: 15px; color: var(--text-primary); line-height: 1.3; }
  .small { font-size: 12px; }

  .picks { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; margin: 6px 0; }
  .pick { font-size: 12px; text-align: left; border: 1px solid var(--border); background: var(--surface-2); border-radius: 7px; padding: 3px 7px; }
  .pick.on { border-color: var(--violet); background: #f1eefd; }
  .pick small { color: var(--text-secondary); }

  .switch { font-size: 12px; border: 1px solid var(--violet); color: var(--violet); background: #f1eefd; border-radius: 7px; padding: 3px 8px; margin: 2px 0 4px; }
  .demo { border: 1px dashed var(--muted-mark); border-radius: 10px; padding: 8px 10px; margin-top: 8px; }
  .demo-head { font-size: 12px; color: var(--text-primary); font-weight: 600; margin-bottom: 4px; }
  .demo-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .demo-title { font-size: 11px; font-weight: 600; margin-bottom: 3px; }
  .demo-note { font-size: 11.5px; margin-top: 6px; }

  .bar-row { display: grid; grid-template-columns: 64px 1fr 34px; gap: 5px; align-items: center; font-size: 11.5px; margin: 2px 0; }
  .bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-primary); }
  .bar-track { height: 9px; background: var(--surface-2); border-radius: 5px; overflow: hidden; }
  .bar-fill { display: block; height: 100%; background: #0d366b; border-radius: 5px; }
  .soft .bar-fill { background: #3987e5; }
  .parked .bar-fill { background: var(--muted-mark); }
  .parked .bar-label { color: var(--text-secondary); }
  .bar-val { text-align: right; font-variant-numeric: tabular-nums; }

  .path { font-size: 14px; }
  .scale { margin: 26px 4px 28px; }
  .track { position: relative; height: 8px; border-radius: 4px; background: var(--surface-2); }
  .band { position: absolute; top: 0; bottom: 0; background: #d6f1e6; border-radius: 0 4px 4px 0; }
  .tick { position: absolute; top: -4px; width: 1px; height: 16px; background: var(--muted-mark); }
  .tick i { position: absolute; top: 18px; left: -24px; width: 48px; text-align: center; font-style: normal; font-size: 10px; line-height: 1.2; }
  .marker { position: absolute; top: -7px; width: 14px; height: 22px; margin-left: -7px; border-radius: 4px; background: var(--violet); box-shadow: 0 0 0 3px rgb(98 80 214 / 0.2); }

  .raw { margin-top: 10px; border-top: 1px solid var(--border); padding-top: 8px; }
  .raw summary { cursor: pointer; font-size: 13px; font-weight: 600; color: var(--violet); }
  h5 { font-size: 12.5px; color: var(--text-primary); margin: 14px 0 6px; }
  h6 { font-size: 12px; color: var(--text-secondary); margin: 4px 0; font-weight: 600; }
  .vec-row { display: grid; grid-template-columns: minmax(320px, 1fr) auto; gap: 18px; align-items: center; }
  .stats { width: auto; }
</style>
