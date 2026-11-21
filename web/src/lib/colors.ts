import { interpolateRgbBasis } from 'd3'

// White theme, cool palette (validated with the dataviz palette checker):
//   sequential  = blue ramp (attention weights; near-zero recedes to white)
//   diverging   = violet (negative) - cool gray (0) - teal (positive)  (vector values)
export const sequential = interpolateRgbBasis(['#f4f7fb', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
const div = interpolateRgbBasis(['#3b2c9e', '#6250d6', '#c9c2f2', '#eef1f5', '#a8e3cd', '#1baf7a', '#0b6e4c'])
export const diverging = (t: number) => div((Math.max(-1, Math.min(1, t)) + 1) / 2)
