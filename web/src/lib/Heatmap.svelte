<script lang="ts">
  import { sequential } from './colors'

  interface Props {
    matrix: number[][]
    rowLabels: string[]
    colLabels: string[]
    rowTitle?: string
    colTitle?: string
    /** cells for which isMasked(r, c) is true are drawn as hatched "not allowed" cells */
    isMasked?: (r: number, c: number) => boolean
    activeRow?: number | null
    activeCol?: number | null
    onhover?: (r: number | null, c: number | null) => void
    maxCell?: number
    /** cell color (defaults to the sequential ramp for 0..1 weights) */
    color?: (v: number) => string
    format?: (v: number) => string
    valueName?: string
  }
  let {
    matrix, rowLabels, colLabels, rowTitle = '', colTitle = '', isMasked,
    activeRow = null, activeCol = null, onhover, maxCell = 26,
    color = sequential, format = (v: number) => (v * 100).toFixed(1) + '%', valueName = 'attention weight',
  }: Props = $props()

  const labelW = 92
  const labelH = 86
  let width = $state(400)
  const cell = $derived(Math.max(9, Math.min(maxCell, (width - labelW - 8) / Math.max(1, colLabels.length))))
  const W = $derived(labelW + cell * colLabels.length + 28)
  const H = $derived(labelH + cell * rowLabels.length)
  let tip = $state<{ r: number; c: number } | null>(null)
  const hatchId = 'hatch-' + Math.random().toString(36).slice(2)

  function enter(r: number, c: number) {
    tip = { r, c }
    onhover?.(r, c)
  }
  function leave() {
    tip = null
    onhover?.(null, null)
  }
</script>

<div class="heatmap" bind:clientWidth={width}>
  <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img"
       aria-label={`Attention weights: rows ${rowTitle}, columns ${colTitle}`}>
    <defs>
      <pattern id={hatchId} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="5" height="5" class="mask-bg" />
        <line x1="0" y1="0" x2="0" y2="5" class="mask-line" />
      </pattern>
    </defs>
    {#each colLabels as label, c}
      <text class="col-label" class:active={c === activeCol || tip?.c === c}
            transform={`translate(${labelW + c * cell + cell / 2 + 3}, ${labelH - 6}) rotate(-60)`}>{label}</text>
    {/each}
    {#each matrix as row, r}
      <text class="row-label" class:active={r === activeRow || tip?.r === r}
            x={labelW - 6} y={labelH + r * cell + cell / 2 + 4}>{rowLabels[r]}</text>
      {#each row as v, c}
        {@const masked = isMasked?.(r, c)}
        <rect x={labelW + c * cell + 1} y={labelH + r * cell + 1} width={cell - 2} height={cell - 2} rx="2"
              fill={masked ? `url(#${hatchId})` : color(v)}
              class:dim={activeRow !== null && r !== activeRow}
              role="presentation"
              onmouseenter={() => enter(r, c)} onmouseleave={leave} />
      {/each}
    {/each}
    {#if activeRow !== null && activeRow < rowLabels.length}
      <rect class="row-outline" x={labelW} y={labelH + activeRow * cell} width={cell * colLabels.length} height={cell} rx="3" />
    {/if}
  </svg>
  {#if tip}
    {@const masked = isMasked?.(tip.r, tip.c)}
    <div class="tooltip" style={`left:${labelW + tip.c * cell + cell}px; top:${labelH + tip.r * cell - 6}px`}>
      <div class="tip-head"><b>{rowLabels[tip.r]}</b> → <b>{colLabels[tip.c]}</b></div>
      {#if masked}
        <div>masked: cannot look here</div>
      {:else}
        <div>{valueName} <b>{format(matrix[tip.r][tip.c])}</b></div>
      {/if}
    </div>
  {/if}
</div>

<style>
  .heatmap { position: relative; width: 100%; overflow-x: auto; }
  svg { display: block; max-width: none; }
  .row-label { text-anchor: end; font: 11px var(--mono); fill: var(--text-secondary); }
  .col-label { font: 11px var(--mono); fill: var(--text-secondary); }
  .active { fill: var(--text-primary); font-weight: 700; }
  rect { transition: opacity 0.15s; }
  rect.dim { opacity: 0.35; }
  .row-outline { fill: none; stroke: var(--text-primary); stroke-width: 1.5; pointer-events: none; }
  .mask-bg { fill: var(--surface-2); }
  .mask-line { stroke: var(--border); stroke-width: 2; }
  .tooltip {
    position: absolute; pointer-events: none; z-index: 5; white-space: nowrap;
    background: var(--surface-1); color: var(--text-primary); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; font-size: 12px; box-shadow: 0 4px 14px rgb(0 0 0 / 0.12);
  }
  .tip-head { font-family: var(--mono); margin-bottom: 2px; }
</style>
