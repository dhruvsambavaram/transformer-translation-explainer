<script lang="ts">
  // Connector between two columns: one line per token row; lit once data has flowed through.
  interface Props { n: number; rowH: number; lit: boolean; active?: boolean; hoverRow?: number | null; mix?: boolean }
  let { n, rowH, lit, active = false, hoverRow = null, mix = false }: Props = $props()
  const W = 26
</script>

<svg class="flow" class:lit class:active width={W} height={n * rowH} aria-hidden="true">
  {#each Array(n) as _, r}
    {#if mix}
      <!-- attention mixes rows: draw faint crossing curves into every row -->
      {#each Array(n) as _, q}
        {#if q !== r}
          <path d={`M0 ${r * rowH + rowH / 2} C ${W / 2} ${r * rowH + rowH / 2}, ${W / 2} ${q * rowH + rowH / 2}, ${W} ${q * rowH + rowH / 2}`}
                class="mixline" class:hl={hoverRow === r || hoverRow === q} />
        {/if}
      {/each}
    {/if}
    <line x1="0" x2={W - 5} y1={r * rowH + rowH / 2} y2={r * rowH + rowH / 2} class="line" class:hl={hoverRow === r} />
    <path d={`M${W - 6} ${r * rowH + rowH / 2 - 3} L${W - 1} ${r * rowH + rowH / 2} L${W - 6} ${r * rowH + rowH / 2 + 3}`} class="head" class:hl={hoverRow === r} />
  {/each}
</svg>

<style>
  .flow { display: block; flex: none; overflow: visible; }
  .line { stroke: var(--muted-mark); stroke-width: 1.5; transition: stroke 0.25s; }
  .head { fill: none; stroke: var(--muted-mark); stroke-width: 1.5; }
  .mixline { fill: none; stroke: var(--muted-mark); stroke-width: 0.6; opacity: 0.0; transition: opacity 0.25s; }
  .lit .line, .lit .head { stroke: var(--series-1); opacity: 0.55; }
  .lit .mixline { opacity: 0.18; stroke: var(--series-1); }
  .active .line, .active .head { stroke: var(--series-1); opacity: 1; stroke-dasharray: 4 3; animation: dash 0.5s linear infinite; }
  .hl { stroke: var(--text-primary) !important; opacity: 1 !important; stroke-width: 2; }
  .mixline.hl { opacity: 0.5 !important; stroke-width: 1; }
  @keyframes dash { to { stroke-dashoffset: -7; } }
</style>
