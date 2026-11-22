<script lang="ts">
  // "How it's built": the encoder as a blueprint, so readers know both layers are the same machine
  // before they see them behave differently.
  import { STATS_BY_MODEL, type ModelId } from './inspect'

  interface Props { params?: number | null; model?: ModelId; onclose?: () => void }
  let { params = null, model = 'original', onclose }: Props = $props()
  const STATS = $derived(STATS_BY_MODEL[model])
  const ORIG = STATS_BY_MODEL.original
</script>

<div class="bp">
  <div class="bp-head">
    <b>How it's built</b>
    <span class="muted">A from-scratch Transformer, trained on 29,000 French–English caption pairs (Multi30k){params ? ` · ${params.toLocaleString()} parameters` : ''}</span>
    {#if onclose}<button class="x" onclick={onclose} aria-label="Hide blueprint">✕</button>{/if}
  </div>

  <div class="flow">
    <div class="box io"><small>input</small><b>French words</b><span>split into pieces like <code>_chien</code></span></div>
    <span class="arr">→</span>
    <div class="box"><small>lookup</small><b>Embedding table</b><span>4,000 rows × 128 numbers<br />× √128, + position waves</span></div>
    <span class="arr">→</span>
    <div class="stack">
      <span class="times">× 2 identical layers</span>
      <div class="layer">
        <div class="box attn"><small>mix between words</small><b>Self-attention</b><span><b>4 heads</b> in parallel,<br />each 32 numbers wide</span></div>
        <span class="arr">→</span>
        <div class="box"><small>tidy up</small><b>Add &amp; LayerNorm</b><span>keep the input, rescale<br />to length ≈ √128</span></div>
        <span class="arr">→</span>
        <div class="box"><small>think per word</small><b>Feed-forward</b><span>128 → 512 → 128</span></div>
        <span class="arr">→</span>
        <div class="box"><small>tidy up</small><b>Add &amp; LayerNorm</b></div>
      </div>
    </div>
    <span class="arr">→</span>
    <div class="box io"><small>output</small><b>Memory</b><span>one 128-number vector<br />per French piece</span></div>
  </div>

  <div class="notes">
    <p><b>Same code, separate weights.</b> Layer 1 and layer 2 are two copies of the same block. Nothing in the design tells them to behave differently;
      whatever they do comes from training, or from what they're fed.</p>
    {#if model === 'fixed'}
      <p><b>The one built-in difference is their input.</b> Layer 1 gets the embedding lookup, layer 2 a LayerNorm output. In this model they're about the same size
        (≈{STATS.inputLen[0].toFixed(0)} vs ≈{STATS.inputLen[1].toFixed(0)} long), because the embedding table starts small (std 1/√128).
        The original model starts it at std 1, so its layer 1 gets vectors ≈{ORIG.inputLen[0].toFixed(0)} long. Switch models in the top bar to compare.</p>
    {:else}
      <p><b>The one built-in difference is their input.</b> Layer 1 gets the embedding lookup (vectors ≈{STATS.inputLen[0].toFixed(0)} long in this model),
        while layer 2 gets a LayerNorm output (≈{STATS.inputLen[1].toFixed(0)} long). Watch what that does to attention: run a sentence and open the <b>🔍 token inspector</b>.</p>
    {/if}
    <p class="muted">The decoder below uses the same blocks, plus a <b>cross-attention</b> step that reads the encoder's memory: that's where translation happens.</p>
  </div>
</div>

<style>
  .bp { border: 1px solid var(--border); border-radius: 14px; background: white; padding: 12px 14px; margin: 4px 0 10px; min-width: max-content; }
  .bp-head { display: flex; gap: 10px; align-items: baseline; margin-bottom: 10px; }
  .bp-head b { font-size: 14px; }
  .muted { color: var(--text-secondary); font-size: 12px; }
  .x { margin-left: auto; border: none; background: none; color: var(--text-secondary); }
  .flow { display: flex; align-items: center; gap: 6px; }
  .stack { display: flex; flex-direction: column; align-items: center; }
  .times { font-size: 11px; font-weight: 700; color: var(--series-1); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 3px; }
  .layer { display: flex; align-items: center; gap: 6px; padding: 6px; border: 1.5px dashed #9ec5f4; border-radius: 12px; background: rgb(244 248 254 / 0.7);
    box-shadow: 4px 4px 0 -1px white, 4px 4px 0 0 #9ec5f4; }
  .box { display: flex; flex-direction: column; border: 1px solid var(--border); border-radius: 9px; padding: 5px 9px; background: white; min-width: 110px; }
  .box small { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-secondary); }
  .box b { font-size: 12.5px; }
  .box span { font-size: 11px; color: var(--text-secondary); line-height: 1.35; }
  .box.attn { border-color: var(--series-1); }
  .box.io { background: var(--surface-2); }
  .arr { color: var(--series-1); font-weight: 700; }
  code { font-family: var(--mono); font-size: 11px; }
  .notes { display: grid; grid-template-columns: repeat(3, minmax(240px, 360px)); gap: 18px; margin-top: 12px; }
  .notes p { margin: 0; font-size: 12.5px; line-height: 1.5; color: var(--text-secondary); }
  .notes b { color: var(--text-primary); }
</style>
