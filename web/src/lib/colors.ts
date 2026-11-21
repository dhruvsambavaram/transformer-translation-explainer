import { interpolateRgbBasis } from 'd3'

// Colors from the validated reference palette (sequential blue, diverging blue <-> red).
const dark = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-color-scheme: dark)').matches

// Sequential: near-zero recedes toward the surface, larger = darker (light) / brighter (dark).
const seqLight = interpolateRgbBasis(['#f3f6fa', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
const seqDark = interpolateRgbBasis(['#22221f', '#104281', '#256abf', '#5598e7', '#9ec5f4', '#cde2fb'])
export const sequential = (t: number) => (dark() ? seqDark : seqLight)(Math.max(0, Math.min(1, t)))

// Diverging: blue (negative) - neutral gray - red (positive).
const divLight = interpolateRgbBasis(['#184f95', '#3987e5', '#b7d3f6', '#f0efec', '#f5b8b2', '#e34948', '#a52a2a'])
const divDark = interpolateRgbBasis(['#9ec5f4', '#3987e5', '#1c3b63', '#383835', '#6b2b2b', '#e66767', '#f5b8b2'])
export const diverging = (t: number) => (dark() ? divDark : divLight)((Math.max(-1, Math.min(1, t)) + 1) / 2)
