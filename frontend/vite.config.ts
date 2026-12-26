import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (
            id.includes("/node_modules/react/") ||
            id.includes("/node_modules/react-dom/") ||
            id.includes("/node_modules/scheduler/")
          )
            return "react";
          if (
            id.includes("/node_modules/recharts/") ||
            id.includes("/node_modules/d3-")
          )
            return "charts";
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    proxy: {
      "/docs": "http://127.0.0.1:8000",
      "/openapi.json": "http://127.0.0.1:8000",
      "/api": "http://127.0.0.1:8000",
    },
  },
});
