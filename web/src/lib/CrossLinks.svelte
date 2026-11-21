<script lang="ts">
  // Bipartite view of cross-attention: French tokens on top, English tokens below.
  // For the selected English position, a line goes to each French token, thicker = more attention.
  interface Props {
    weights: number[][] // [T][S]
    src: string[]
    tgt: string[] // predicted English tokens, one per decoder position
    step: number
    onstep?: (t: number) => void
  }
  let { weights, src, tgt, step, onstep }: Props = $props()

  let width = $state(700)
  const pad = 30
  const top = 34
  const bottom = 150
  const sx = (i: number) => pad + (i + 0.5) * ((width - 2 * pad) / src.length)
  const tx = (i: number) => pad + (i + 0.5) * ((width - 2 * pad) / tgt.length)
  const row = $derived(weights[step] ?? [])
  const maxIdx = $derived(row.indexOf(Math.max(...row)))
</script>

<div class="links" bind:clientWidth={width}>
  <svg {width} height={bottom + 40} role="img" aria-label="Cross-attention from English to French tokens">
    {#each row as w, s}
      <path d={`M ${tx(step)} ${bottom - 12} C ${tx(step)} ${(top + bottom) / 2}, ${sx(s)} ${(top + bottom) / 2}, ${sx(s)} ${top + 10}`}
            class="link" style={`stroke-width:${0.5 + w * 9}px; opacity:${0.12 + 0.88 * w}`} />
    {/each}
    {#each src as label, s}
      <text class="tok" class:hot={s === maxIdx} x={sx(s)} y={top} transform={`rotate(-35 ${sx(s)} ${top})`}>{label}</text>
      <text class="pct" x={sx(s)} y={top + 22}>{row[s] !== undefined && row[s] >= 0.05 ? Math.round(row[s] * 100) + '%' : ''}</text>
    {/each}
    {#each tgt as label, t}
      <g role="button" tabindex="0" class="tgt" class:current={t === step}
         onclick={() => onstep?.(t)} onkeydown={(e) => e.key === 'Enter' && onstep?.(t)}>
        <rect x={tx(t) - 4} y={bottom - 6} width="8" height="8" rx="2" />
        <text x={tx(t)} y={bottom + 18} transform={`rotate(35 ${tx(t)} ${bottom + 18})`}>{label}</text>
      </g>
    {/each}
  </svg>
</div>

<style>
  .links { width: 100%; }
  svg { display: block; overflow: visible; }
  .link { fill: none; stroke: var(--series-1); stroke-linecap: round; }
  .tok { font: 12px var(--mono); fill: var(--text-secondary); text-anchor: start; }
  .tok.hot { fill: var(--text-primary); font-weight: 700; }
  .pct { font: 10px var(--sans); fill: var(--text-secondary); text-anchor: middle; }
  .tgt { cursor: pointer; }
  .tgt rect { fill: var(--border); }
  .tgt text { font: 12px var(--mono); fill: var(--text-secondary); }
  .tgt.current rect { fill: var(--series-1); }
  .tgt.current text { fill: var(--text-primary); font-weight: 700; }
  .tgt:focus-visible { outline: 2px solid var(--series-1); }
</style>
