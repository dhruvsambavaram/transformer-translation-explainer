<script lang="ts">
  import { onMount } from 'svelte'
  import * as ort from 'onnxruntime-web/wasm'
  import { Translator, type Translation } from './lib/translator'
  import Heatmap from './lib/Heatmap.svelte'
  import VectorGrid from './lib/VectorGrid.svelte'
  import CrossLinks from './lib/CrossLinks.svelte'
  import ProbBars from './lib/ProbBars.svelte'
  import LossChart from './lib/LossChart.svelte'

  const BASE = import.meta.env.BASE_URL
  ort.env.wasm.numThreads = 1

  interface Example { fr: string; en: string; greedy: string; beam: string }
  interface Metrics {
    signature: string
    greedy: { bleu: number; seconds: number }
    beam: { bleu: number; seconds: number }
    training: { train_loss: number[]; val_loss: number[]; trainable_parameters: number; training_minutes: number; best_val_perplexity: number; epochs: number }
  }

  let translator = $state<Translator | null>(null)
  let loadError = $state('')
  let examples = $state<Example[]>([])
  let metrics = $state<Metrics | null>(null)
  let input = $state('Un chien noir court dans la neige.')
  let reference = $state('')
  let method = $state<'greedy' | 'beam'>('beam')
  let result = $state<Translation | null>(null)
  let busy = $state(false)
  let step = $state(0)
  let playing = $state(false)
  let encLayer = $state(0), encHead = $state(-1)
  let decLayer = $state(1), decHead = $state(-1)
  let crossLayer = $state(1), crossHead = $state(-1)
  let hoverSrc = $state<number | null>(null)

  const heads = [-1, 0, 1, 2, 3]
  const headName = (h: number) => (h < 0 ? 'mean' : `head ${h + 1}`)
  const pick = (attn: number[][][][], layer: number, head: number) => {
    const L = attn[layer]
    if (head >= 0) return L[head]
    return L[0].map((row, r) => row.map((_, c) => L.reduce((s, h) => s + h[r][c], 0) / L.length))
  }
  const decInputs = $derived(result ? result.steps.map((s) => s.inputId === 2 ? '<bos>' : translator!.en.label(s.inputId)) : [])

  onMount(async () => {
    try {
      const [t, ex, m] = await Promise.all([
        Translator.load(`${BASE}model/`),
        fetch(`${BASE}model/examples.json`).then((r) => r.json()),
        fetch(`${BASE}model/metrics.json`).then((r) => r.json()),
      ])
      translator = t
      examples = ex
      metrics = m
      await run()
    } catch (e) {
      loadError = String(e)
    }
  })

  async function run() {
    if (!translator || !input.trim()) return
    busy = true
    playing = false
    result = await translator.translate(input, method)
    // open on an early content word (more interesting than the final <eos>)
    step = Math.min(2, result.steps.length - 1)
    busy = false
  }

  function useExample(i: number) {
    input = examples[i].fr
    reference = examples[i].en
    run()
  }

  async function play() {
    if (!result) return
    playing = true
    for (step = 0; step < result.steps.length && playing; step++) {
      await new Promise((r) => setTimeout(r, 650))
    }
    step = Math.min(step, result.steps.length - 1)
    playing = false
  }
</script>

<header>
  <div class="wrap">
    <p class="eyebrow">Transformer Translation Explainer</p>
    <h1>How a small Transformer translates French into English, one token at a time</h1>
    <p class="lede">
      A 2.5M-parameter encoder–decoder Transformer, written from scratch in PyTorch and trained for
      6.4 minutes on a laptop CPU using the Multi30k image-caption dataset. It runs <b>live in your browser</b>
      (ONNX Runtime WebAssembly). Type a French sentence and step through every stage.
    </p>
  </div>
</header>

<main class="wrap">
  <section class="card input-card">
    <label for="fr">French input</label>
    <div class="row">
      <input id="fr" bind:value={input} onkeydown={(e) => e.key === 'Enter' && run()} placeholder="Une femme joue de la guitare." />
      <div class="seg" role="radiogroup" aria-label="Decoding method">
        <button class:on={method === 'greedy'} role="radio" aria-checked={method === 'greedy'} onclick={() => { method = 'greedy'; run() }}>Greedy</button>
        <button class:on={method === 'beam'} role="radio" aria-checked={method === 'beam'} onclick={() => { method = 'beam'; run() }}>Beam (k=3)</button>
      </div>
      <button class="primary" onclick={run} disabled={!translator || busy}>{busy ? 'Translating…' : 'Translate'}</button>
    </div>
    <div class="examples">
      <span>Try a test-set sentence:</span>
      {#each examples.slice(0, 8) as ex, i}
        <button class="chip" onclick={() => useExample(i)} title={ex.en}>{ex.fr.length > 38 ? ex.fr.slice(0, 36) + '…' : ex.fr}</button>
      {/each}
    </div>
    {#if loadError}
      <p class="error">Could not load the model: {loadError}</p>
    {:else if !translator}
      <p class="muted">Loading the model (≈10 MB)…</p>
    {/if}
    {#if result}
      <div class="output">
        <div><span class="tag">English ({result.method === 'beam' ? 'beam search' : 'greedy'})</span><p class="big">{result.text}</p></div>
        {#if reference && examples.some((e) => e.fr === input)}
          <div><span class="tag">Human reference</span><p class="ref">{reference}</p></div>
        {/if}
        <p class="muted small">{result.steps.length} decoder steps · {result.ms.toFixed(0)} ms in your browser</p>
      </div>
    {/if}
  </section>

  {#if result && translator}
    {@const S = result.srcLabels.length}
    <nav class="pipeline" aria-label="Model stages">
      <a href="#tokens">1 · Tokenize</a><span>→</span>
      <a href="#embed">2 · Embed + position</a><span>→</span>
      <a href="#encoder">3 · Encoder ×2</a><span>→</span>
      <a href="#decoder">4 · Masked decoder ×2</a><span>→</span>
      <a href="#cross">5 · Cross-attention</a><span>→</span>
      <a href="#next">6 · Next token</a>
    </nav>

    <section class="card" id="tokens">
      <h2><span class="badge">1</span> Tokenization: text → subword IDs</h2>
      <p>
        The model never sees letters or whole words. A <b>byte-pair-encoding</b> tokenizer (SentencePiece, 4,000 pieces per language,
        learned only from the training sentences) splits the sentence into frequent chunks. <code>_</code> marks the start of a word.
        Special tokens <code>&lt;bos&gt;</code>/<code>&lt;eos&gt;</code> mark the beginning and end.
      </p>
      <div class="tokens">
        {#each result.srcLabels as label, i}
          <span class="token" class:hl={hoverSrc === i} role="presentation"
                onmouseenter={() => (hoverSrc = i)} onmouseleave={() => (hoverSrc = null)}>
            <span class="piece">{label}</span><span class="id">{result.srcIds[i]}</span>
          </span>
        {/each}
      </div>
    </section>

    <section class="card" id="embed">
      <h2><span class="badge">2</span> Embedding + sinusoidal position</h2>
      <p>
        Each ID is looked up in a learned table and becomes a vector of <b>128 numbers</b> (scaled by √128). Attention by itself has
        no sense of order, so a fixed <b>sinusoidal position encoding</b> (sin/cos waves of different frequencies) is added.
        Notice the smooth wave pattern in the middle grid. It's identical for every sentence and changes only with position.
      </p>
      <div class="three">
        <div><h3>Token embedding</h3><VectorGrid rows={result.tokEmbed} labels={result.srcLabels} scale={3} activeRow={hoverSrc} /></div>
        <div><h3>+ Position encoding</h3><VectorGrid rows={result.posEnc} labels={result.srcLabels} scale={1} activeRow={hoverSrc} /></div>
        <div><h3>= Encoder input</h3><VectorGrid rows={result.embed} labels={result.srcLabels} scale={3} activeRow={hoverSrc} /></div>
      </div>
      <p class="legend-note"><i class="sw neg"></i>negative <i class="sw zero"></i>≈ 0 <i class="sw pos"></i>positive · hover a cell for its value</p>
    </section>

    <section class="card" id="encoder">
      <h2><span class="badge">3</span> Encoder self-attention: French words look at each other</h2>
      <p>
        In each of the 2 encoder layers, every French token builds a <b>query</b>, <b>key</b> and <b>value</b> (4 heads × 32 numbers).
        Its attention weights are <code>softmax(Q·Kᵀ / √32)</code>: each <b>row</b> below sums to 100% and shows where that token gathers
        information from. A feed-forward network (128 → 512 → 128), skip connections and LayerNorm follow.
      </p>
      <div class="controls">
        <span>Layer</span>{#each [0, 1] as l}<button class:on={encLayer === l} onclick={() => (encLayer = l)}>{l + 1}</button>{/each}
        <span>Head</span>{#each heads as h}<button class:on={encHead === h} onclick={() => (encHead = h)}>{headName(h)}</button>{/each}
      </div>
      <Heatmap matrix={pick(result.encAttn, encLayer, encHead)} rowLabels={result.srcLabels} colLabels={result.srcLabels}
               rowTitle="query (French)" colTitle="key (French)" activeRow={hoverSrc}
               onhover={(r) => (hoverSrc = r)} />
      <p class="axis-note">rows = token doing the looking · columns = token being looked at · darker = more attention</p>
    </section>

    <section class="card stepper">
      <div class="step-controls">
        <button class="primary" onclick={play} disabled={playing}>{playing ? 'Playing…' : '▶ Replay decoding'}</button>
        <input type="range" min="0" max={result.steps.length - 1} bind:value={step} aria-label="Decoder step" />
        <span class="step-label">step {step + 1}/{result.steps.length}: predicting <b>{result.steps[step].chosen.label}</b></span>
      </div>
      <div class="sofar">
        {#each result.outLabels as label, t}
          <button class="token small" class:done={t < step} class:now={t === step} class:future={t > step} onclick={() => (step = t)}>{label}</button>
        {/each}
      </div>
      <p class="muted small">The decoder writes English left to right. Use the slider (or click a token) to choose which step the next three panels show.</p>
    </section>

    <section class="card" id="decoder">
      <h2><span class="badge">4</span> Masked decoder self-attention: no peeking at the future</h2>
      <p>
        The decoder reads the English it has written so far, starting from <code>&lt;bos&gt;</code>. A <b>causal mask</b> (hatched cells)
        forbids attending to later positions, so training on whole sentences works the same way as generating one token at a time.
      </p>
      <div class="controls">
        <span>Layer</span>{#each [0, 1] as l}<button class:on={decLayer === l} onclick={() => (decLayer = l)}>{l + 1}</button>{/each}
        <span>Head</span>{#each heads as h}<button class:on={decHead === h} onclick={() => (decHead = h)}>{headName(h)}</button>{/each}
      </div>
      <Heatmap matrix={pick(result.selfAttn, decLayer, decHead)} rowLabels={decInputs} colLabels={decInputs}
               rowTitle="query (English so far)" colTitle="key (English so far)"
               isMasked={(r, c) => c > r} activeRow={step} />
    </section>

    <section class="card" id="cross">
      <h2><span class="badge">5</span> Cross-attention: which French words drive each English word</h2>
      <p>
        This is where translation happens. Each decoder position sends a query to the <b>encoder output</b> and pulls in
        information from the relevant French tokens. Pick a step to see the alignment. The model was never given a dictionary or
        word alignments; these links emerge purely from training on sentence pairs.
      </p>
      <div class="controls">
        <span>Layer</span>{#each [0, 1] as l}<button class:on={crossLayer === l} onclick={() => (crossLayer = l)}>{l + 1}</button>{/each}
        <span>Head</span>{#each heads as h}<button class:on={crossHead === h} onclick={() => (crossHead = h)}>{headName(h)}</button>{/each}
      </div>
      <CrossLinks weights={pick(result.crossAttn, crossLayer, crossHead)} src={result.srcLabels} tgt={result.outLabels}
                  {step} onstep={(t) => (step = t)} />
      <details>
        <summary>Full alignment matrix (all steps)</summary>
        <Heatmap matrix={pick(result.crossAttn, crossLayer, crossHead)} rowLabels={result.outLabels} colLabels={result.srcLabels}
                 rowTitle="English output token" colTitle="French token" activeRow={step} />
      </details>
    </section>

    <section class="card" id="next">
      <h2><span class="badge">6</span> Next-token prediction</h2>
      <p>
        The last decoder vector is projected onto all 4,000 English pieces, and a softmax turns the scores into probabilities.
        <b>Greedy</b> decoding always takes the top bar. <b>Beam search</b> keeps the 3 best partial sentences, ranked by
        <code>Σ log p / L^0.6</code>, so an early low-probability choice can still win if it leads somewhere better.
      </p>
      <div class="two">
        <div>
          <h3>Top candidates at step {step + 1}</h3>
          <ProbBars top={result.steps[step].top} chosen={result.steps[step].chosen} />
        </div>
        <div>
          {#if result.steps[step].beams}
            <h3>Beams kept after step {step + 1}</h3>
            <table class="beams">
              <thead><tr><th>#</th><th>partial translation</th><th>Σ log p</th><th>score</th></tr></thead>
              <tbody>
                {#each result.steps[step].beams! as b, i}
                  <tr class:best={i === 0}><td>{i + 1}</td><td>{b.text}{b.done ? ' ⏹' : ''}</td>
                    <td class="numc">{b.logp.toFixed(2)}</td><td class="numc">{b.score.toFixed(3)}</td></tr>
                {/each}
              </tbody>
            </table>
            <p class="muted small">⏹ = finished with &lt;eos&gt;. Score = Σ log p / L^0.6 (higher is better).</p>
          {:else}
            <h3>Greedy decoding</h3>
            <p class="muted">Greedy keeps a single hypothesis: the highlighted bar. Switch to <b>Beam (k=3)</b> above to watch three hypotheses compete.</p>
          {/if}
        </div>
      </div>
    </section>
  {/if}

  {#if metrics}
    <section class="card" id="results">
      <h2>Results on the 1,000-sentence Multi30k test set</h2>
      <div class="two">
        <div>
          <table class="results">
            <thead><tr><th>Decoding</th><th>Beam width</th><th>BLEU</th><th>Time (CPU)</th></tr></thead>
            <tbody>
              <tr><td>Greedy</td><td>1</td><td class="numc">{metrics.greedy.bleu.toFixed(2)}</td><td class="numc">{metrics.greedy.seconds.toFixed(1)} s</td></tr>
              <tr><td>Beam search</td><td>3</td><td class="numc"><b>{metrics.beam.bleu.toFixed(2)}</b></td><td class="numc">{metrics.beam.seconds.toFixed(1)} s</td></tr>
            </tbody>
          </table>
          <p class="muted small">SacreBLEU <code>{metrics.signature}</code></p>
          <ul class="facts">
            <li><b>{metrics.training.trainable_parameters.toLocaleString()}</b> trainable parameters (2 encoder + 2 decoder layers, d=128, 4 heads, FFN 512)</li>
            <li>{metrics.training.epochs} epochs in {metrics.training.training_minutes} min on CPU · AdamW 3e-4 · gradient clipping 1.0</li>
            <li>Best validation perplexity <b>{metrics.training.best_val_perplexity}</b></li>
            <li>Beam search gains <b>+{(metrics.beam.bleu - metrics.greedy.bleu).toFixed(1)} BLEU</b> for ~{(metrics.beam.seconds / metrics.greedy.seconds).toFixed(0)}× the decoding time.</li>
          </ul>
        </div>
        <div>
          <h3>Training curve</h3>
          <LossChart train={metrics.training.train_loss} val={metrics.training.val_loss} />
        </div>
      </div>
    </section>
  {/if}
</main>

<footer class="wrap">
  <p>
    Inspired by <a href="https://poloclub.github.io/transformer-explainer/">Transformer Explainer</a> (Georgia Tech Polo Club) and
    <a href="https://bbycroft.net/llm">LLM Visualization</a> (Brendan Bycroft), which visualize decoder-only GPT models. This project
    applies the idea to an encoder–decoder translation model. Data: <a href="https://github.com/multi30k/dataset">Multi30k</a>.
    · <a href="https://github.com/dhruvsambavaram/transformer-translation-explainer">Source on GitHub</a>
  </p>
</footer>
