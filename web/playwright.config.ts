import { defineConfig } from "@playwright/test";
import { loadEnv } from "vite";
import path from "node:path";

const env = {
  ...loadEnv("test", path.resolve(process.cwd(), ".."), ""),
  ...process.env,
};
const baseURL = env.WEB_BASE_URL;
const webHost = env.WEB_HOST;
const webPort = env.WEB_PORT;
const apiProxyTarget = env.VITE_API_PROXY_TARGET;

if (!baseURL || !webHost || !webPort || !apiProxyTarget) {
  throw new Error("Set service values in the environment or .env before running Playwright.");
}

export default defineConfig({
  testDir: "./tests/e2e",
  timeout: 30_000,
  use: {
    baseURL,
    browserName: "chromium",
    channel: "chrome",
    trace: "on-first-retry",
  },
  webServer: [
    {
      command: ".venv/bin/python scripts/run_api.py",
      url: `${apiProxyTarget}/api/health`,
      reuseExistingServer: true,
      cwd: "..",
    },
    {
      command: "npm run dev -- --host 127.0.0.1",
      url: baseURL,
      reuseExistingServer: true,
      env: {
        WEB_HOST: webHost,
        WEB_PORT: webPort,
        VITE_API_PROXY_TARGET: apiProxyTarget,
      },
    },
  ],
});
