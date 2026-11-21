<script lang="ts">
  import type { Candidate } from './translator'

  // Top-k next-token probabilities. The token the decoder actually picked is emphasised; the rest are gray.
  interface Props { top: Candidate[]; chosen: Candidate }
  let { top, chosen }: Props = $props()
  const rows = $derived(top.some((c) => c.id === chosen.id) ? top : [...top.slice(0, -1), chosen])
  const max = $derived(Math.max(...rows.map((r) => r.p), 1e-6))
</script>

<table class="bars">
  <caption class="sr-only">Next-token probabilities</caption>
  <tbody>
    {#each rows as c (c.id)}
      <tr class:chosen={c.id === chosen.id}>
        <th scope="row">{c.label}</th>
        <td class="bar-cell">
          <div class="bar" style={`width:${(c.p / max) * 100}%`} title={`${c.label}: ${(c.p * 100).toFixed(2)}%`}></div>
        </td>
        <td class="num">{(c.p * 100).toFixed(1)}%</td>
      </tr>
    {/each}
  </tbody>
</table>

<style>
  .bars { width: 100%; border-collapse: separate; border-spacing: 0 2px; }
  th { font: 12px var(--mono); color: var(--text-secondary); text-align: right; padding-right: 8px; width: 110px; font-weight: 400; white-space: nowrap; }
  .bar-cell { padding: 0; }
  .bar { height: 14px; border-radius: 0 4px 4px 0; background: var(--muted-mark); min-width: 2px; }
  .chosen .bar { background: var(--series-1); }
  .chosen th { color: var(--text-primary); font-weight: 700; }
  .num { font: 12px var(--sans); color: var(--text-secondary); padding-left: 8px; width: 52px; text-align: right; font-variant-numeric: tabular-nums; }
  .chosen .num { color: var(--text-primary); font-weight: 600; }
</style>
