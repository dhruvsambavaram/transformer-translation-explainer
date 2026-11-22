<script lang="ts">
  import { onMount } from 'svelte'
  import * as ort from 'onnxruntime-web/wasm'
  import {
    Translator, isDone, beamScore,
    type EncodedSource, type DecoderPass, type Candidate, type Hyp, type BeamStep, type Matrix, type Attn,
  } from './lib/translator'
  import { EOS } from './lib/tokenizer'
  import MiniMatrix from './lib/MiniMatrix.svelte'
  import Flow from './lib/Flow.svelte'
  import ProbBars from './lib/ProbBars.svelte'
  import AttentionDetail from './lib/AttentionDetail.svelte'
  import CrossLinks from './lib/CrossLinks.svelte'
  import VectorGrid from './lib/VectorGrid.svelte'
  import LossChart from './lib/LossChart.svelte'
  import TokenInspector from './lib/TokenInspector.svelte'
  import Blueprint from './lib/Blueprint.svelte'
  import { MODELS, firstContentWord, type ModelId } from './lib/inspect'

  ort.env.wasm.numThreads = 1
  const BASE = import.meta.env.BASE_URL
  const ROW = 22
  const VW = 84 // width of vector / attention thumbnails

  type Mode = 'greedy' | 'sample' | 'beam'
  type Kind = 'tokens' | 'embed' | 'self' | 'masked' | 'cross' | 'ffn' | 'memory' | 'out' | 'inspect'
  interface Sel { lane: 'enc' | 'dec'; kind: Kind; layer: number; tok?: number }
  interface Gen {
    mode: Mode
    pass: DecoderPass
    cands: Candidate[]
    picked: number // index into cands, -1 if the chosen token is outside the list
    tokenId: number
    temperature: number
    beam?: BeamStep
    beamView: number
  }
  interface Example { fr: string; en: string }
  interface Metrics {
    signature: string
    greedy: { bleu: number; seconds: number }
    beam: { bleu: number; seconds: number }
    training: { train_loss: number[]; val_loss: number[]; trainable_parameters: number; training_minutes: number; best_val_perplexity: number; epochs: number }
  }

  let tr = $state<Translator | null>(null)
  let loadError = $state('')
  // which trained model is running; the fixed one is only downloaded when picked
  let model = $state<ModelId>(new URLSearchParams(location.search).get('model') === 'fixed' ? 'fixed' : 'original')
  let loadingModel = $state(false)
  const loaded = new Map<ModelId, { tr: Translator; examples: Example[]; metrics: Metrics }>()
  let examples = $state<Example[]>([])
  let metrics = $state<Metrics | null>(null)

  let input = $state('Un chien noir court dans la neige.')
  let src = $state<EncodedSource | null>(null)
  let phase = $state<'idle' | 'encoding' | 'ready' | 'generating' | 'done'>('idle')
  let mode = $state<Mode>('greedy')
  let temperature = $state(1)
  let topK = $state(5)
  let animate = $state(true)

  let prefix = $state<number[]>([])
  let prefixLogp = 0
  let beams = $state<Hyp[]>([{ ids: [], logp: 0 }])
  let history = $state<Gen[]>([])
  let view = $state(-1)

  let encStage = $state(-1)
  let decStage = $state(-1)
  let caption = $state('Type or pick a French sentence, then press Try.')
  let sel = $state<Sel | null>(null)
  let hoverEnc = $state<number | null>(null)
  let hoverDec = $state<number | null>(null)
  let autoPin = $state(false) // inspector was opened for the reader after Try, not by a click
  let showBlueprint = $state(false)

  const ENC_CAPTIONS = [
    'Tokenize: the French sentence is split into subword pieces from a 4,000-piece vocabulary.',
    'Embed: each piece becomes 128 numbers, plus a sine/cosine "position" pattern so order is known.',
    'Encoder layer 1 · self-attention: every French token looks at every other French token.',
    'Encoder layer 1 · feed-forward: each token is transformed on its own (128 → 512 → 128).',
    'Encoder layer 2 · self-attention: a second round of mixing context between French tokens.',
    'Encoder layer 2 · feed-forward: per-token processing again.',
    'Memory ready: one context-aware vector per French token, kept for every decoder step.',
  ]
  const DEC_CAPTIONS = [
    'Decoder input: <bos> plus the English written so far.',
    'Embed the English tokens (128 numbers + position).',
    'Layer 1 · masked self-attention: each English token looks only at earlier English tokens.',
    'Layer 1 · cross-attention: English queries look into the French memory.',
    'Layer 1 · feed-forward (128 → 512 → 128).',
    'Layer 2 · masked self-attention.',
    'Layer 2 · cross-attention: decide which French words matter for the next word.',
    'Layer 2 · feed-forward.',
    'Output: the last row is projected onto 4,000 English pieces → softmax → probabilities.',
  ]

  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
  const meanHeads = (a: Attn, l: number): Matrix =>
    a[l][0].map((row, r) => row.map((_, c) => (a[l][0][r][c] + a[l][1][r][c] + a[l][2][r][c] + a[l][3][r][c]) / 4))
  const done = $derived(mode === 'beam' ? beams.every((b) => isDone(b.ids)) : isDone(prefix))
  const current = $derived(view >= 0 ? history[view] : null)
  const pass = $derived(current ? (current.beam ? current.beam.passes[current.beamView] ?? current.pass : current.pass) : null)
  /** French token pinned by the token inspector; highlighted across the encoder lane */
  const pinned = $derived(sel?.kind === 'inspect' ? sel.tok ?? null : null)
  const encHL = $derived(hoverEnc ?? pinned)
  const busy = $derived(phase === 'encoding' || phase === 'generating')
  const englishIds = $derived(mode === 'beam' ? beams[0].ids : prefix)
  const englishText = $derived(tr ? tr.en.decode(englishIds) : '')

  async function loadModel(id: ModelId) {
    let m = loaded.get(id)
    if (!m) {
      const dir = `${BASE}${MODELS[id].dir}`
      const [t, ex, me] = await Promise.all([
        Translator.load(dir),
        fetch(`${dir}examples.json`).then((r) => r.json()),
        fetch(`${dir}metrics.json`).then((r) => r.json()),
      ])
      m = { tr: t, examples: ex, metrics: me }
      loaded.set(id, m)
    }
    return m
  }

  function resetRun() {
    src = null
    sel = null
    autoPin = false
    history = []
    view = -1
    prefix = []
    prefixLogp = 0
    beams = [{ ids: [], logp: 0 }]
    encStage = -1
    decStage = -1
    phase = 'idle'
  }

  /** Switch models. If a sentence was running, re-run it on the new model so the two can be compared. */
  async function switchModel(id: ModelId, rerun = phase !== 'idle') {
    if (id === model || busy || loadingModel) return
    const prev = model
    model = id
    loadingModel = true
    loadError = ''
    try {
      const m = await loadModel(id)
      tr = m.tr
      examples = m.examples
      metrics = m.metrics
      const url = new URL(location.href)
      if (id === 'fixed') url.searchParams.set('model', 'fixed')
      else url.searchParams.delete('model')
      window.history.replaceState(null, '', url)
    } catch (e) {
      model = prev
      loadError = String(e)
      return
    } finally {
      loadingModel = false
    }
    resetRun()
    caption = `Switched to the ${MODELS[id].label} model (${MODELS[id].blurb}).`
    if (rerun) await tryIt()
  }

  onMount(async () => {
    try {
      const m = await loadModel(model)
      tr = m.tr
      examples = m.examples
      metrics = m.metrics
    } catch (e) {
      loadError = String(e)
    }
  })

  const stateOf = (stage: number, cur: number) => (cur < stage ? 'idle' : cur === stage ? 'active' : 'done')

  async function tryIt() {
    if (!tr || !input.trim() || busy) return
    phase = 'encoding'
    sel = null
    history = []
    view = -1
    prefix = []
    prefixLogp = 0
    beams = [{ ids: [], logp: 0 }]
    decStage = -1
    src = await tr.encode(input)
    for (let s = 0; s < ENC_CAPTIONS.length; s++) {
      encStage = s
      caption = ENC_CAPTIONS[s]
      if (animate) await sleep(520)
    }
    encStage = 99
    const first = firstContentWord(src.labels)
    sel = { lane: 'enc', kind: 'inspect', layer: 0, tok: first }
    autoPin = true
    caption = `Encoded ${src.ids.length} French tokens in ${src.ms.toFixed(0)} ms. The 🔍 token inspector below is following "${src.labels[first].replace(/^_/, '')}". Click any French word to follow it, or press Generate to write English.`
    phase = 'ready'
  }

  async function playDecoder(fast = false) {
    for (let s = 0; s < DEC_CAPTIONS.length; s++) {
      decStage = s
      caption = DEC_CAPTIONS[s]
      if (animate && !fast) await sleep(330)
    }
    decStage = 99
  }

  async function step(withAnimation = true) {
    if (!tr || !src || done) return
    let gen: Gen
    if (mode === 'beam') {
      const bs = await tr.beamStep(src, beams, 3)
      const best = bs.candidates[0]
      const shown = bs.passes[best.parent] ? best.parent : bs.passes.findIndex((p) => p)
      const p = bs.passes[shown]!
      const cands = tr.candidates(p.logp, 8)
      // if the best hypothesis had already finished, it carries its last token (<eos>) forward
      const tokenId = best.token >= 0 ? best.token : best.ids.at(-1)!
      gen = { mode, pass: p, cands, picked: cands.findIndex((c) => c.id === tokenId), tokenId, temperature: 1, beam: bs, beamView: shown }
      history = [...history, gen]
      view = history.length - 1
      if (withAnimation) await playDecoder()
      beams = bs.after
    } else {
      const p = await tr.forward(src, prefix)
      let cands: Candidate[], picked: number
      if (mode === 'greedy') {
        cands = tr.candidates(p.logp, 8)
        picked = 0
      } else {
        ;({ cands, pick: picked } = tr.sample(p.logp, temperature, topK))
      }
      gen = { mode, pass: p, cands, picked, tokenId: cands[picked].id, temperature, beamView: 0 }
      history = [...history, gen]
      view = history.length - 1
      if (withAnimation) await playDecoder()
      prefix = [...prefix, gen.tokenId]
      prefixLogp += p.logp[gen.tokenId]
    }
    const word = tr.en.label(gen.tokenId)
    caption = gen.mode === 'greedy'
      ? `Greedy picked the most likely token "${word}" (${(gen.cands[0].p * 100).toFixed(1)}%).`
      : gen.mode === 'sample'
        ? `Sampled "${word}" from the top-${topK} at temperature ${temperature.toFixed(1)}. Re-roll to try another pick.`
        : `Beam search kept the 3 best of ${gen.beam!.candidates.length} candidates. Best so far: "${tr.en.decode(beams[0].ids)}".`
  }

  async function generate() {
    if (busy || done) return
    phase = 'generating'
    await step(true)
    phase = done ? 'done' : 'ready'
    if (done) caption = `Finished: <eos> reached. Click any word in the timeline to replay its forward pass.`
  }

  async function finish() {
    if (busy || done) return
    phase = 'generating'
    while (!done) await step(false)
    await playDecoder(true)
    phase = 'done'
    caption = `Finished in ${history.length} steps. Click any word in the timeline to replay its forward pass.`
  }

  async function reroll() {
    if (!tr || busy || mode !== 'sample' || !history.length) return
    const last = history[history.length - 1]
    if (last.mode !== 'sample') return
    phase = 'generating'
    prefix = prefix.slice(0, -1)
    prefixLogp -= last.pass.logp[last.tokenId]
    const { cands, pick } = tr.sample(last.pass.logp, temperature, topK)
    const gen: Gen = { ...last, cands, picked: pick, tokenId: cands[pick].id, temperature }
    history = [...history.slice(0, -1), gen]
    view = history.length - 1
    decStage = 8
    if (animate) await sleep(350)
    decStage = 99
    prefix = [...prefix, gen.tokenId]
    prefixLogp += last.pass.logp[gen.tokenId]
    caption = `Re-rolled: sampled "${tr.en.label(gen.tokenId)}" this time.`
    phase = isDone(prefix) ? 'done' : 'ready'
  }

  function setMode(m: Mode) {
    if (m === mode || busy) return
    if (m === 'beam') beams = [{ ids: [...prefix], logp: prefixLogp }]
    else if (mode === 'beam') { prefix = [...beams[0].ids]; prefixLogp = beams[0].logp }
    mode = m
    if (phase === 'done' && !done) phase = 'ready'
  }

  async function replay(i: number) {
    if (busy) return
    view = i
    const prev = phase
    phase = 'generating'
    await playDecoder()
    caption = `Replayed step ${i + 1}: predicting "${tr!.en.label(history[i].tokenId)}".`
    phase = prev
  }

  function open(lane: 'enc' | 'dec', kind: Kind, layer = 0) {
    sel = sel && sel.lane === lane && sel.kind === kind && sel.layer === layer ? null : { lane, kind, layer }
    setTimeout(() => document.getElementById('detail')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 30)
  }
  function inspect(i: number) {
    const first = pinned === null
    autoPin = false
    sel = { lane: 'enc', kind: 'inspect', layer: 0, tok: i }
    if (first) setTimeout(() => document.getElementById('inspector')?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 30)
  }
  const isSel = (lane: string, kind: string, layer = 0) => sel?.lane === lane && sel?.kind === kind && sel?.layer === layer

  function useExample(i: number) {
    input = examples[i].fr
    tryIt()
  }
</script>

<!-- ───────────── reusable column snippets ───────────── -->
{#snippet vecCol(title: string, sub: string, rows: Matrix | null, n: number, st: string, lane: 'enc' | 'dec', kind: Kind, layer: number, hover: number | null, last = false)}
  <button class={`col ${st}`} class:selected={isSel(lane, kind, layer)} onclick={() => open(lane, kind, layer)} disabled={!rows}>
    <span class="col-title">{title}</span><span class="col-sub">{sub}</span>
    <span class="col-body" style={`height:${n * ROW}px`}>
      {#if rows}<MiniMatrix {rows} rowH={ROW} width={VW} kind="vector" activeRow={hover} highlightRow={last ? n - 1 : null} />{/if}
    </span>
  </button>
{/snippet}

{#snippet attnCol(title: string, sub: string, rows: Matrix | null, n: number, st: string, lane: 'enc' | 'dec', kind: Kind, layer: number, hover: number | null, causal = false)}
  <button class={`col attn ${st}`} class:selected={isSel(lane, kind, layer)} onclick={() => open(lane, kind, layer)} disabled={!rows}>
    <span class="col-title">{title}</span><span class="col-sub">{sub}</span>
    <span class="col-body" style={`height:${n * ROW}px`}>
      {#if rows}<MiniMatrix {rows} rowH={ROW} width={VW} kind="attn" activeRow={hover} {causal} />{/if}
    </span>
  </button>
{/snippet}

<header class="topbar">
  <div class="brand">
    <span class="logo">FR→EN</span>
    <div>
      <b>Transformer Translation Explainer</b>
      <span class="tagline">A from-scratch Transformer translating French, live in your browser</span>
    </div>
  </div>
  <div class="inputrow">
    <input id="fr" bind:value={input} disabled={busy} onkeydown={(e) => e.key === 'Enter' && tryIt()} aria-label="French sentence" />
    <select aria-label="Example sentences" onchange={(e) => { const i = +(e.currentTarget as HTMLSelectElement).value; if (i >= 0) useExample(i) }} disabled={busy}>
      <option value="-1">Examples ▾</option>
      {#each examples.slice(0, 20) as ex, i}<option value={i}>{ex.fr}</option>{/each}
    </select>
    <button class="primary big" onclick={tryIt} disabled={!tr || busy || loadingModel}>{phase === 'idle' ? 'Try ▶' : 'Try again ↺'}</button>
    <select class="model" aria-label="Model" title="Which trained model runs. Same architecture; only the embedding table's starting size differs."
            value={model} onchange={(e) => switchModel((e.currentTarget as HTMLSelectElement).value as ModelId)} disabled={busy || loadingModel}>
      {#each Object.entries(MODELS) as [id, m]}<option value={id}>{m.label}</option>{/each}
    </select>
  </div>
  {#if loadError}<p class="error">Could not load the model: {loadError}</p>{:else if !tr || loadingModel}<p class="loading">Loading the 10 MB {MODELS[model].label} model into your browser…</p>{/if}
</header>

<div class="caption" aria-live="polite"><span class="dot" class:pulsing={busy}></span>{caption}</div>

<main>
  <div class="canvas">
    <!-- ───────────── ENCODER LANE ───────────── -->
    <section class="lane" aria-label="Encoder">
      <div class="lane-label"><b>Encoder</b><span>reads the French sentence: runs once</span>
        <span class="bp-chip">2 identical layers · 4 heads each · 32 numbers per head</span>
        {#if src}<button class="bp-link" onclick={() => (showBlueprint = !showBlueprint)}>{showBlueprint ? 'Hide blueprint' : 'ⓘ How it\'s built'}</button>{/if}
      </div>
      {#if !src || showBlueprint}
        <Blueprint params={metrics?.training.trainable_parameters ?? null} {model} onclose={src ? () => (showBlueprint = false) : undefined} />
      {/if}
      {#if src}
        {@const n = src.ids.length}
        <div class="lane-row">
          <div class={`col tokens ${stateOf(0, encStage)}`} class:selected={isSel('enc', 'tokens') || pinned !== null}>
            {#if encStage >= 99 && (autoPin || pinned === null)}<span class="coach" class:pulse={autoPin}>👆 Click a word to follow it</span>{/if}
            <button class="col-head" onclick={() => open('enc', 'tokens')} title="How the sentence was tokenized">
              <span class="col-title">Tokens</span><span class="col-sub">click one ↓</span>
            </button>
            <span class="col-body">
              {#each src.labels as l, i}
                <button class="tok" class:hl={encHL === i} class:pinned={pinned === i} style={`height:${ROW}px`}
                        onmouseenter={() => (hoverEnc = i)} onmouseleave={() => (hoverEnc = null)}
                        onclick={() => inspect(i)} title={`Follow ${l} through the encoder`}>{l}</button>
              {/each}
            </span>
          </div>
          <Flow {n} rowH={ROW} lit={encStage >= 1} active={encStage === 1} hoverRow={encHL} />
          {@render vecCol('Embedding', '+ position', src.embed, n, stateOf(1, encStage), 'enc', 'embed', 0, encHL)}
          <Flow {n} rowH={ROW} lit={encStage >= 2} active={encStage === 2} hoverRow={encHL} />
          {#each [0, 1] as l}
            <div class="layer" class:on={encStage >= 2 + l * 2}>
              <span class="layer-label">Encoder layer {l + 1}</span>
              <div class="layer-row">
                {@render attnCol('Self-attn', '4 heads', meanHeads(src.attn, l), n, stateOf(2 + l * 2, encStage), 'enc', 'self', l, encHL)}
                <Flow {n} rowH={ROW} lit={encStage >= 3 + l * 2} active={encStage === 3 + l * 2} hoverRow={encHL} />
                {@render vecCol('Feed-fwd', '128→512→128', src.hidden[l], n, stateOf(3 + l * 2, encStage), 'enc', 'ffn', l, encHL)}
              </div>
            </div>
            <Flow {n} rowH={ROW} lit={encStage >= 4 + l * 2} active={encStage === 4 + l * 2} hoverRow={encHL} />
          {/each}
          <button class={`col memory ${stateOf(6, encStage)}`} class:selected={isSel('enc', 'memory')} onclick={() => open('enc', 'memory')}>
            <span class="col-title">Memory</span><span class="col-sub">keys & values</span>
            <span class="col-body">
              {#each src.labels as l, i}<span class="tok mem" class:hl={encHL === i} style={`height:${ROW}px`}>{l}</span>{/each}
            </span>
          </button>
        </div>
      {:else}
        <div class="placeholder">That's the machine. Press <b>Try ▶</b> to run it on your French sentence.</div>
      {/if}
    </section>

    <div class="bus" class:on={encStage >= 99}>
      <span>⇣ The memory feeds every <b>cross-attention</b> block below. The decoder asks it "which French words matter now?"</span>
    </div>

    <!-- ───────────── DECODER LANE ───────────── -->
    <section class="lane" aria-label="Decoder">
      <div class="lane-label"><b>Decoder</b><span>writes English: one forward pass per Generate</span></div>
      {#if src}
        {@const labels = pass ? pass.inputLabels : ['<bos>']}
        {@const n = labels.length}
        {@const d = decStage}
        <div class="lane-row">
          <button class={`col tokens ${pass ? stateOf(0, d) : 'idle'}`} class:selected={isSel('dec', 'tokens')} onclick={() => open('dec', 'tokens')} disabled={!pass}>
            <span class="col-title">So far</span><span class="col-sub">English input</span>
            <span class="col-body">
              {#each labels as l, i}
                <span class="tok" class:hl={hoverDec === i} class:lastrow={i === n - 1} role="presentation" style={`height:${ROW}px`}
                      onmouseenter={() => (hoverDec = i)} onmouseleave={() => (hoverDec = null)}>{l}</span>
              {/each}
            </span>
          </button>
          <Flow {n} rowH={ROW} lit={!!pass && d >= 1} active={d === 1} hoverRow={hoverDec} />
          {@render vecCol('Embedding', '+ position', pass?.embed ?? null, n, pass ? stateOf(1, d) : 'idle', 'dec', 'embed', 0, hoverDec)}
          <Flow {n} rowH={ROW} lit={!!pass && d >= 2} active={d === 2} hoverRow={hoverDec} />
          {#each [0, 1] as l}
            <div class="layer" class:on={!!pass && d >= 2 + l * 3}>
              <span class="layer-label">Decoder layer {l + 1}</span>
              <div class="layer-row">
                {@render attnCol('Masked', 'self-attn', pass ? meanHeads(pass.selfAttn, l) : null, n, pass ? stateOf(2 + l * 3, d) : 'idle', 'dec', 'masked', l, hoverDec, true)}
                <Flow {n} rowH={ROW} lit={!!pass && d >= 3 + l * 3} active={d === 3 + l * 3} hoverRow={hoverDec} />
                {@render attnCol('Cross-attn', '⇡ memory', pass ? meanHeads(pass.crossAttn, l) : null, n, pass ? stateOf(3 + l * 3, d) : 'idle', 'dec', 'cross', l, hoverDec)}
                <Flow {n} rowH={ROW} lit={!!pass && d >= 4 + l * 3} active={d === 4 + l * 3} hoverRow={hoverDec} />
                {@render vecCol('Feed-fwd', '128→512→128', pass?.hidden[l] ?? null, n, pass ? stateOf(4 + l * 3, d) : 'idle', 'dec', 'ffn', l, hoverDec, l === 1)}
              </div>
            </div>
            <Flow {n} rowH={ROW} lit={!!pass && d >= 5 + l * 3} active={d === 5 + l * 3} hoverRow={hoverDec} />
          {/each}
          <button class={`col out ${pass ? stateOf(8, d) : 'idle'}`} class:selected={isSel('dec', 'out')} onclick={() => open('dec', 'out')} disabled={!pass}>
            <span class="col-title">Next word</span><span class="col-sub">softmax over 4,000</span>
            <span class="col-body out-body">
              {#if current && d >= 8}
                <ProbBars cands={current.cands} picked={d >= 99 ? current.picked : null} sampled={current.mode === 'sample'} compact />
              {:else}
                <span class="muted small">{pass ? 'computing…' : 'waiting for Generate'}</span>
              {/if}
            </span>
          </button>
        </div>
      {:else}
        <div class="placeholder">The decoder waits until the French sentence is encoded.</div>
      {/if}
    </section>
  </div>

  {#if src && pinned !== null}
    <TokenInspector {src} index={pinned} {model} auto={autoPin} onpick={inspect} onclose={() => { sel = null; autoPin = false }}
                    onswitch={(m) => switchModel(m, true)} />
  {/if}

  <!-- ───────────── GENERATE CONTROLS ───────────── -->
  {#if src}
    <section class="controls-card">
      <div class="ctrl-row">
        <div class="seg" role="radiogroup" aria-label="Decoding mode">
          {#each [['greedy', 'Greedy'], ['sample', 'Sample'], ['beam', 'Beam k=3']] as [m, label]}
            <button role="radio" aria-checked={mode === m} class:on={mode === m} onclick={() => setMode(m as Mode)} disabled={busy}>{label}</button>
          {/each}
        </div>
        {#if mode === 'sample'}
          <label class="slider">Temperature <b>{temperature.toFixed(1)}</b>
            <input type="range" min="0.1" max="2" step="0.1" bind:value={temperature} disabled={busy} /></label>
          <label class="slider">Top-k
            <select bind:value={topK} disabled={busy}>{#each [3, 5, 10, 20] as k}<option value={k}>{k}</option>{/each}</select></label>
        {/if}
        <span class="spacer"></span>
        <label class="toggle"><input type="checkbox" bind:checked={animate} /> Animate</label>
        {#if mode === 'sample'}<button onclick={reroll} disabled={busy || !history.length || history.at(-1)?.mode !== 'sample'}>🎲 Re-roll step</button>{/if}
        <button onclick={finish} disabled={busy || done || phase === 'encoding'}>⏩ Finish</button>
        <button class="primary big" onclick={generate} disabled={busy || done || phase === 'encoding'}>
          {done ? '✓ Done' : mode === 'beam' ? 'Generate next step ▶' : 'Generate next word ▶'}
        </button>
      </div>
      <p class="mode-help">
        {#if mode === 'greedy'}<b>Greedy</b>: always take the highest bar. The same input always gives the same translation.
        {:else if mode === 'sample'}<b>Sample</b>: divide the scores by the temperature, keep the top-{topK}, and roll a die. Low temperature ≈ greedy; high temperature = more surprising words.
        {:else}<b>Beam search</b>: every click extends all 3 partial translations by one word and keeps the best 3 by Σ log p / L<sup>0.6</sup>.{/if}
      </p>

      {#if mode === 'beam'}
        <table class="beams">
          <thead><tr><th>Beam</th><th>Translation so far</th><th class="numc">Σ log p</th><th class="numc">score</th></tr></thead>
          <tbody>
            {#each beams as b, i}
              <tr class:best={i === 0}><td>{['#1', '#2', '#3'][i]}</td><td>{tr?.en.decode(b.ids) || '<bos>'}{b.ids.at(-1) === EOS ? ' ⏹' : ''}</td>
                <td class="numc">{b.logp.toFixed(2)}</td><td class="numc">{beamScore(b).toFixed(3)}</td></tr>
            {/each}
          </tbody>
        </table>
      {:else}
        <div class="english">
          <span class="tag">English so far</span>
          <span class="eng-text">{englishText || '…'}</span>
        </div>
      {/if}

      {#if history.length}
        <div class="timeline">
          <span class="tag">Timeline</span>
          {#each history as h, i}
            {#if !(i === history.length - 1 && decStage < 99)}
            <button class="tl" class:now={i === view} onclick={() => replay(i)} disabled={busy}
                    title={`${h.mode} · replay this forward pass`}>{tr?.en.label(h.tokenId)}{h.mode === 'sample' ? '🎲' : ''}</button>
            {/if}
          {/each}
        </div>
      {/if}
      {#if phase === 'done'}<p class="final">✓ <b>{englishText}</b></p>{/if}
    </section>
  {/if}

  <!-- ───────────── DETAIL PANEL ───────────── -->
  <section id="detail" class="detail-card">
    {#if !src}
      <p class="hint">After you press <b>Try</b>, click any block on the canvas to open it here.</p>
    {:else if !sel}
      <p class="hint">💡 Click any block (Embedding, Self-attn, Cross-attn, Feed-fwd, Next word) to see the math inside it, or click a French token to follow it through the encoder.</p>
    {:else if sel.kind === 'inspect'}
      <p class="hint">The token inspector is open just below the canvas. Click another French token to switch, or ✕ to close it.</p>
    {:else if sel.lane === 'enc' && sel.kind === 'tokens'}
      <h3>Tokenization</h3>
      <p class="note">A byte-pair-encoding tokenizer (SentencePiece, 4,000 pieces, learned from the training sentences) splits text into frequent chunks. <code>_</code> marks the start of a word.</p>
      <div class="chips">{#each src.labels as l, i}<span class="chip"><span class="mono">{l}</span><small>{src.ids[i]}</small></span>{/each}</div>
    {:else if sel.lane === 'enc' && sel.kind === 'embed'}
      <h3>Embedding + sinusoidal position</h3>
      <p class="note">Each ID looks up a learned row of 128 numbers (×√128). Attention has no built-in sense of order, so a fixed sine/cosine wave pattern is added for each position. Notice the smooth stripes in the middle grid.</p>
      <div class="three">
        <div><h4>Token embedding</h4><VectorGrid rows={src.tokEmbed} labels={src.labels} scale={3} /></div>
        <div><h4>+ Position encoding</h4><VectorGrid rows={src.posEnc} labels={src.labels} scale={1} /></div>
        <div><h4>= Encoder input</h4><VectorGrid rows={src.embed} labels={src.labels} scale={3} /></div>
      </div>
      <p class="legend-note"><i class="sw neg"></i>negative <i class="sw zero"></i>≈ 0 <i class="sw pos"></i>positive</p>
    {:else if sel.lane === 'enc' && sel.kind === 'self'}
      <AttentionDetail title={`Encoder layer ${sel.layer + 1} · self-attention`} weights={src.attn} scores={src.scores} layer={sel.layer}
                       rowLabels={src.labels} colLabels={src.labels}
                       note="Each row is one French token asking 'which other French tokens help me understand myself?'. Every token can see the whole sentence." />
    {:else if sel.kind === 'ffn'}
      {@const rows = sel.lane === 'enc' ? src.hidden[sel.layer] : pass?.hidden[sel.layer]}
      {@const labels = sel.lane === 'enc' ? src.labels : pass?.inputLabels ?? []}
      <h3>{sel.lane === 'enc' ? 'Encoder' : 'Decoder'} layer {sel.layer + 1} · feed-forward network</h3>
      <p class="note">Attention mixes information <i>between</i> tokens; the feed-forward network then processes each token <i>on its own</i>:
        128 numbers → 512 (ReLU) → 128, followed by a skip connection and LayerNorm. Below: each token's 128-number vector leaving this layer.</p>
      {#if rows}<VectorGrid {rows} {labels} scale={2} />{/if}
    {:else if sel.lane === 'enc' && sel.kind === 'memory'}
      <h3>Encoder memory</h3>
      <p class="note">The final encoder vectors. They are computed once and reused at every decoder step as the keys and values for cross-attention.</p>
      <VectorGrid rows={src.hidden[1]} labels={src.labels} scale={2} />
    {:else if !pass}
      <p class="hint">Press <b>Generate</b> to run the decoder first.</p>
    {:else if sel.kind === 'tokens'}
      <h3>Decoder input</h3>
      <p class="note">The decoder starts from <code>&lt;bos&gt;</code>; after every step the chosen word is appended and the whole prefix goes through again. Only the <b>last row</b> predicts the next word.</p>
      <div class="chips">{#each pass.inputLabels as l, i}<span class="chip"><span class="mono">{l}</span><small>{pass.inputIds[i]}</small></span>{/each}</div>
    {:else if sel.kind === 'embed'}
      <h3>English embedding + position</h3>
      <p class="note">Separate 128-number embeddings for English pieces, plus the same sinusoidal position pattern.</p>
      <VectorGrid rows={pass.embed} labels={pass.inputLabels} scale={3} />
    {:else if sel.kind === 'masked'}
      <AttentionDetail title={`Decoder layer ${sel.layer + 1} · masked self-attention`} weights={pass.selfAttn} scores={pass.selfScores} layer={sel.layer}
                       rowLabels={pass.inputLabels} colLabels={pass.inputLabels} causal activeRow={pass.inputLabels.length - 1}
                       note="English tokens look at earlier English tokens only. Future positions are masked to −∞ before softmax (hatched), so the model can't cheat during training." />
    {:else if sel.kind === 'cross'}
      <h3>Decoder layer {sel.layer + 1} · cross-attention (where translation happens)</h3>
      <p class="note">The query comes from the English side, while keys and values come from the French memory. For the last row (the one predicting the next word) you can see which French words it reads. Nobody gave the model a dictionary; these alignments come from training alone.</p>
      <CrossLinks weights={meanHeads(pass.crossAttn, sel.layer)} src={src.labels} tgt={pass.inputLabels} step={pass.inputLabels.length - 1} />
      <AttentionDetail title="Per head" weights={pass.crossAttn} scores={pass.crossScores} layer={sel.layer}
                       rowLabels={pass.inputLabels} colLabels={src.labels} activeRow={pass.inputLabels.length - 1}
                       note="Rows: English query tokens · columns: French memory tokens." />
    {:else if sel.kind === 'out' && current}
      <h3>Next-word prediction</h3>
      <p class="note">The last row's 128 numbers are multiplied by a 128 × 4,000 matrix (one score per English piece), then softmax turns the scores into probabilities.
        {#if current.mode === 'sample'}Here the scores were divided by temperature {current.temperature.toFixed(1)} and the top-{current.cands.length} were renormalised before rolling the die.{/if}</p>
      <div class="two">
        <div><h4>Candidates</h4><ProbBars cands={current.cands} picked={current.picked} sampled={current.mode === 'sample'} /></div>
        {#if current.beam}
          <div>
            <h4>All beam candidates this step (best 3 kept)</h4>
            <table class="beams">
              <thead><tr><th>from</th><th>candidate</th><th class="numc">score</th><th></th></tr></thead>
              <tbody>
                {#each current.beam.candidates as c}
                  <tr class:pruned={!c.kept} class:best={c === current.beam.candidates[0]}>
                    <td>{['#1', '#2', '#3'][c.parent]}</td><td>{tr?.en.decode(c.ids)}{c.done ? ' ⏹' : ''}</td>
                    <td class="numc">{c.score.toFixed(3)}</td><td>{c.kept ? '✓ kept' : '✗ pruned'}</td></tr>
                {/each}
              </tbody>
            </table>
            <div class="beamview">Show forward pass of beam:
              {#each current.beam.passes as p, i}{#if p}<button class:on={current.beamView === i} onclick={() => (history[view].beamView = i)}>{['#1', '#2', '#3'][i]}</button>{/if}{/each}
            </div>
          </div>
        {/if}
      </div>
    {/if}
  </section>

  <!-- ───────────── ABOUT ───────────── -->
  {#if metrics}
    <details class="about">
      <summary>About this model ({MODELS[model].label}): results & training</summary>
      <div class="two">
        <div>
          <table class="beams">
            <thead><tr><th>Decoding</th><th>Beam width</th><th class="numc">BLEU</th><th class="numc">Time (CPU)</th></tr></thead>
            <tbody>
              <tr><td>Greedy</td><td>1</td><td class="numc">{metrics.greedy.bleu.toFixed(2)}</td><td class="numc">{metrics.greedy.seconds.toFixed(1)} s</td></tr>
              <tr><td>Beam search</td><td>3</td><td class="numc"><b>{metrics.beam.bleu.toFixed(2)}</b></td><td class="numc">{metrics.beam.seconds.toFixed(1)} s</td></tr>
            </tbody>
          </table>
          <p class="muted small">1,000-sentence Multi30k test set · SacreBLEU <code>{metrics.signature}</code></p>
          <ul class="facts">
            <li><b>{metrics.training.trainable_parameters.toLocaleString()}</b> parameters · 2 encoder + 2 decoder layers · d=128 · 4 heads · FFN 512</li>
            <li>{metrics.training.epochs} epochs in {metrics.training.training_minutes} min on a laptop CPU · AdamW 3e-4</li>
            <li>Best validation perplexity <b>{metrics.training.best_val_perplexity}</b></li>
          </ul>
        </div>
        <div><h4>Training curve</h4><LossChart train={metrics.training.train_loss} val={metrics.training.val_loss} /></div>
      </div>
    </details>
  {/if}
</main>

<footer>
  Inspired by <a href="https://poloclub.github.io/transformer-explainer/">Transformer Explainer</a> and
  <a href="https://bbycroft.net/llm">LLM Visualization</a>, applied to an encoder–decoder translation model ·
  Data: <a href="https://github.com/multi30k/dataset">Multi30k</a> ·
  <a href="https://github.com/dhruvsambavaram/transformer-translation-explainer">Source on GitHub</a>
</footer>
