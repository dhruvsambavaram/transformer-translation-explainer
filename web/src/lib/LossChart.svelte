<script lang="ts">
  import { scaleLinear } from 'd3'

  interface Props { train: number[]; val: number[] }
  let { train, val }: Props = $props()

  let width = $state(520)
  const height = 240
  const m = { t: 14, r: 92, b: 34, l: 40 }
  const x = $derived(scaleLinear().domain([1, train.length]).range([m.l, width - m.r]))
  const y = $derived(scaleLinear().domain([2, 5.5]).range([height - m.b, m.t]))
  const path = (vals: number[]) => vals.map((v, i) => `${i ? 'L' : 'M'}${x(i + 1)},${y(v)}`).join('')
  let hover = $state<number | null>(null)

  function move(e: PointerEvent) {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect()
    const i = Math.round(x.invert(e.clientX - r.left)) - 1
    hover = i >= 0 && i < train.length ? i : null
  }
</script>

<div class="chart" bind:clientWidth={width}>
  <div class="legend">
    <span><i style="background:var(--series-1)"></i>Train loss</span>
    <span><i style="background:var(--series-2)"></i>Validation loss</span>
  </div>
  <svg {width} {height} role="img" aria-label="Training and validation loss per epoch"
       onpointermove={move} onpointerleave={() => (hover = null)}>
    {#each [2, 3, 4, 5] as t}
      <line class="grid" x1={m.l} x2={width - m.r} y1={y(t)} y2={y(t)} />
      <text class="tick" x={m.l - 8} y={y(t) + 4} text-anchor="end">{t}</text>
    {/each}
    {#each [1, 5, 10, 15] as t}
      <text class="tick" x={x(t)} y={height - m.b + 18} text-anchor="middle">{t}</text>
    {/each}
    <text class="tick" x={(m.l + width - m.r) / 2} y={height - 2} text-anchor="middle">epoch</text>
    {#if hover !== null}
      <line class="cross" x1={x(hover + 1)} x2={x(hover + 1)} y1={m.t} y2={height - m.b} />
    {/if}
    <path d={path(train)} class="line" style="stroke:var(--series-1)" />
    <path d={path(val)} class="line" style="stroke:var(--series-2)" />
    <text class="direct" x={x(train.length) + 8} y={y(train.at(-1)!) + 10}>train {train.at(-1)!.toFixed(2)}</text>
    <text class="direct" x={x(val.length) + 8} y={y(val.at(-1)!) - 4}>val {val.at(-1)!.toFixed(2)}</text>
    {#if hover !== null}
      <circle cx={x(hover + 1)} cy={y(train[hover])} r="4" style="fill:var(--series-1)" class="dot" />
      <circle cx={x(hover + 1)} cy={y(val[hover])} r="4" style="fill:var(--series-2)" class="dot" />
    {/if}
  </svg>
  {#if hover !== null}
    <div class="tooltip" style={`left:${Math.min(x(hover + 1) + 10, width - 160)}px; top:${m.t}px`}>
      <b>Epoch {hover + 1}</b><br />
      train {train[hover].toFixed(3)} · val {val[hover].toFixed(3)}<br />
      val perplexity {Math.exp(val[hover]).toFixed(2)}
    </div>
  {/if}
</div>

<style>
  .chart { position: relative; width: 100%; }
  svg { display: block; }
  .legend { display: flex; gap: 16px; font-size: 12px; color: var(--text-secondary); margin-bottom: 4px; }
  .legend i { display: inline-block; width: 12px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
  .grid { stroke: var(--grid); }
  .tick { font-size: 11px; fill: var(--text-secondary); }
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
  .direct { font-size: 11px; fill: var(--text-secondary); }
  .cross { stroke: var(--text-secondary); stroke-dasharray: 3 3; }
  .dot { stroke: var(--surface-1); stroke-width: 2; }
  .tooltip {
    position: absolute; pointer-events: none; font-size: 12px; line-height: 1.5;
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
    box-shadow: 0 4px 14px rgb(0 0 0 / 0.12);
  }
</style>
