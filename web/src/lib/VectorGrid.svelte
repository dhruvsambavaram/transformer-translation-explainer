<script lang="ts">
  import { diverging } from './colors'

  // Each row is one token's 128-number vector, drawn as a strip of colored cells.
  interface Props { rows: number[][]; labels: string[]; scale?: number; activeRow?: number | null }
  let { rows, labels, scale = 3, activeRow = null }: Props = $props()

  const labelW = 92
  let width = $state(600)
  const dims = $derived(rows[0]?.length ?? 0)
  const cw = $derived(Math.max(2, (width - labelW - 4) / Math.max(1, dims)))
  const ch = 14
  let tip = $state<{ r: number; c: number; x: number } | null>(null)
</script>

<div class="grid" bind:clientWidth={width}>
  <svg width={labelW + cw * dims} height={rows.length * (ch + 2)} role="img" aria-label="Token vectors">
    {#each rows as row, r}
      <text class="label" class:active={r === activeRow} x={labelW - 6} y={r * (ch + 2) + ch - 3}>{labels[r]}</text>
      {#each row as v, c}
        <rect x={labelW + c * cw} y={r * (ch + 2)} width={cw} height={ch} fill={diverging(v / scale)}
              role="presentation" onmouseenter={() => (tip = { r, c, x: labelW + c * cw })} onmouseleave={() => (tip = null)} />
      {/each}
    {/each}
  </svg>
  {#if tip}
    <div class="tooltip" style={`left:${tip.x + 8}px; top:${tip.r * (ch + 2) - 30}px`}>
      <span class="mono">{labels[tip.r]}</span> · dim {tip.c}: <b>{rows[tip.r][tip.c].toFixed(3)}</b>
    </div>
  {/if}
</div>

<style>
  .grid { position: relative; width: 100%; overflow-x: auto; }
  svg { display: block; }
  .label { text-anchor: end; font: 11px var(--mono); fill: var(--text-secondary); }
  .active { fill: var(--text-primary); font-weight: 700; }
  .tooltip {
    position: absolute; pointer-events: none; white-space: nowrap; font-size: 12px;
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px;
    box-shadow: 0 4px 14px rgb(0 0 0 / 0.12);
  }
  .mono { font-family: var(--mono); }
</style>
