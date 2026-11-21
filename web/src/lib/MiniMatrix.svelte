<script lang="ts">
  // Compact canvas drawing of a [rows][cols] matrix whose rows line up with the token rows of a lane.
  // kind = 'vector': diverging colors (embedding / hidden vectors); 'attn': sequential 0..1 (attention weights).
  import { diverging, sequential } from './colors'

  interface Props {
    rows: number[][]
    rowH: number
    width: number
    kind: 'vector' | 'attn'
    activeRow?: number | null
    highlightRow?: number | null
    causal?: boolean
    scale?: number
  }
  let { rows, rowH, width, kind, activeRow = null, highlightRow = null, causal = false, scale = 3 }: Props = $props()
  let canvas: HTMLCanvasElement

  $effect(() => {
    const dpr = window.devicePixelRatio || 1
    const H = rows.length * rowH
    canvas.width = width * dpr
    canvas.height = H * dpr
    const ctx = canvas.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, H)
    const cols = rows[0]?.length ?? 0
    const cw = width / Math.max(1, cols)
    const gap = 2
    for (let r = 0; r < rows.length; r++) {
      const faded = activeRow !== null && r !== activeRow
      ctx.globalAlpha = faded ? 0.3 : 1
      for (let c = 0; c < cols; c++) {
        if (causal && c > r) {
          ctx.fillStyle = getComputedStyle(canvas).getPropertyValue('--surface-2') || '#eee'
        } else {
          ctx.fillStyle = kind === 'attn' ? sequential(rows[r][c]) : diverging(rows[r][c] / scale)
        }
        ctx.fillRect(c * cw, r * rowH + gap / 2, Math.ceil(cw), rowH - gap)
      }
    }
    ctx.globalAlpha = 1
    if (highlightRow !== null && highlightRow < rows.length) {
      ctx.strokeStyle = getComputedStyle(canvas).getPropertyValue('--series-1') || '#2a78d6'
      ctx.lineWidth = 2
      ctx.strokeRect(1, highlightRow * rowH + 1, width - 2, rowH - 2)
    }
  })
</script>

<canvas bind:this={canvas} style={`width:${width}px;height:${rows.length * rowH}px`} aria-hidden="true"></canvas>

<style>
  canvas { display: block; border-radius: 3px; }
</style>
