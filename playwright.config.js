import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests/browser",
  fullyParallel: true,
  reporter: "list",
  timeout: 30_000,
  use: {
    baseURL: "http://127.0.0.1:4173",
    browserName: "chromium",
    headless: true
  },
  webServer: {
    command: "node scripts/serve-browser-tests.js",
    url: "http://127.0.0.1:4173/tests/browser/fixture.html",
    reuseExistingServer: !process.env.CI,
    timeout: 15_000
  }
});
