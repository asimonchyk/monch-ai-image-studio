import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const backend = process.env.STUDIO_BACKEND ?? "http://127.0.0.1:7860";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": backend },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 800 },
});
