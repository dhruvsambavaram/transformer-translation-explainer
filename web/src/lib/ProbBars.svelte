<script lang="ts">
  import type { Candidate } from './translator'

  // Next-token candidates. The picked token (once revealed) is blue; the rest stay gray.
  interface Props { cands: Candidate[]; picked?: number | null; compact?: boolean; sampled?: boolean }
  let { cands, picked = null, compact = false, sampled = false }: Props = $props()
  const max = $derived(Math.max(...cands.map((c) => c.p), 1e-6))
</script>

<table class="bars" class:compact>
  <caption class="sr-only">Next-token probabilities</caption>
  <tbody>
    {#each cands as c, i (c.id)}
      <tr class:picked={i === picked}>
        <th scope="row">{c.label}</th>
        <td class="bar-cell"><div class="bar" style={`width:${(c.p / max) * 100}%`}></div></td>
        <td class="pct">{c.p >= 0.0995 ? (c.p * 100).toFixed(0) : (c.p * 100).toFixed(1)}%</td>
        <td class="mark">{i === picked ? (sampled ? '🎲' : '◀') : ''}</td>
      </tr>
    {/each}
  </tbody>
</table>

<style>
  .bars { width: 100%; border-collapse: separate; border-spacing: 0 2px; }
  th { font: 12px var(--mono); color: var(--text-secondary); text-align: right; padding-right: 6px; width: 72px; max-width: 72px; overflow: hidden; text-overflow: ellipsis; font-weight: 400; white-space: nowrap; }
  .bar-cell { padding: 0; }
  .bar { height: 13px; border-radius: 0 4px 4px 0; background: var(--muted-mark); min-width: 2px; transition: width 0.3s; }
  .picked .bar { background: var(--series-1); }
  .picked th { color: var(--text-primary); font-weight: 700; }
  .pct { font: 11px var(--sans); color: var(--text-secondary); padding-left: 6px; width: 40px; text-align: right; font-variant-numeric: tabular-nums; }
  .picked .pct { color: var(--text-primary); font-weight: 600; }
  .mark { width: 16px; font-size: 11px; color: var(--series-1); }
  .compact th { width: 60px; max-width: 60px; }
</style>
