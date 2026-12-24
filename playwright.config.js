import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./tests/browser",
  fullyParallel: true,
  reporter: "list",
  timeout: 30_000,
  use: {
    baseURL: "http://127.0.0.1:4173",
    headless: true
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], browserName: "chromium" }
    },
    {
      name: "firefox",
      use: { ...devices["Desktop Firefox"], browserName: "firefox" }
    },
    {
      name: "edge",
      use: { ...devices["Desktop Edge"], browserName: "chromium", channel: "msedge" }
    }
  ],
  webServer: {
    command: "node scripts/serve-browser-tests.js",
    url: "http://127.0.0.1:4173/tests/browser/fixture.html",
    reuseExistingServer: !process.env.CI,
    timeout: 15_000
  }
});
