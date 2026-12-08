import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run dev` (port 5173) sends /api to the backend on this machine.
// In Docker, nginx does the same (see nginx.conf).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
});
