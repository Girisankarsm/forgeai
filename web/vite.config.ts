import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig(({ mode }) => {
  const env = {
    ...loadEnv(mode, path.resolve(__dirname, ".."), ""),
    ...process.env,
  };
  const proxyTarget = env.VITE_API_PROXY_TARGET;

  return {
    plugins: [react()],
    resolve: {
      alias: {
        "@": path.resolve(__dirname, "./src"),
      },
    },
    server: {
      host: env.WEB_HOST,
      port: env.WEB_PORT ? Number(env.WEB_PORT) : undefined,
      proxy: proxyTarget ? { "/api": proxyTarget } : undefined,
    },
  };
});
