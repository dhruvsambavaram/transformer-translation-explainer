import { svelte } from '@sveltejs/vite-plugin-svelte'
import { defineConfig } from 'vite'

// Served from https://<user>.github.io/transformer-translation-explainer/ on GitHub Pages
// (and at the same path by `npm run dev` / `npm run preview`).
export default defineConfig({
  base: '/transformer-translation-explainer/',
  plugins: [svelte()],
  optimizeDeps: { exclude: ['onnxruntime-web'] },
})
