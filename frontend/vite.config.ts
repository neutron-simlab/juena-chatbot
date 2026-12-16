import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  // The API serves the built files under this address (src/juena/server/page.py).
  base: '/next/',
  plugins: [react()],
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
