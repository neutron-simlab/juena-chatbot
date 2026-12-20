import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';

const SWITCH_STYLES = 'input-switch-polyfill/input-switch-polyfill.css';

/** The switch polyfill fetches its stylesheet from next to its own file, which a build does not copy: put it there. */
const switchPolyfillStyles: Plugin = {
  name: 'switch-polyfill-styles',
  apply: 'build',
  generateBundle() {
    this.emitFile({ type: 'asset', fileName: 'assets/input-switch-polyfill.css',
      source: readFileSync(createRequire(import.meta.url).resolve(SWITCH_STYLES)) });
  },
};

export default defineConfig({
  // The API serves the built files under this address (src/juena/server/page.py).
  base: '/next/',
  plugins: [react(), switchPolyfillStyles],
  // Served from node_modules as it is, so the polyfill finds its stylesheet there too.
  optimizeDeps: { exclude: ['input-switch-polyfill'] },
  server: {
    port: 5173,
    strictPort: true, // JUENA_PUBLIC_URL names this port, so it must not change by itself
    // `npm run dev` only serves the page. Everything else comes from the API.
    // Vite compares the whole address, so `?` may follow a name: /chats?limit=100
    proxy: {
      '^/(auth|chats|threads|artifacts|research|ui-config|juena)([/?]|$)': `http://localhost:${process.env.API_PORT ?? 8080}`,
    },
  },
});
