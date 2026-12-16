import { defineConfig, devices } from '@playwright/test';

// Start these tests with `./juena page-test`. It prepares an empty database
// and builds the page first.
const address = 'http://localhost:19624';

export default defineConfig({
  testDir: 'tests/browser',
  workers: 1, // all tests share one signed-in user
  forbidOnly: !!process.env.CI,
  use: {
    ...devices['Desktop Chrome'], baseURL: `${address}/next/`, trace: 'retain-on-failure',
    // Set PLAYWRIGHT_CHROMIUM_EXECUTABLE to use a Chrome or Chromium that is already on this
    // computer. Otherwise run `npx playwright install chromium` once.
    launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE },
  },
  projects: [
    { name: 'prepare', testMatch: 'prepare.ts' },
    { name: 'chromium', dependencies: ['prepare'], use: { storageState: 'test-results/signed-in.json' } },
  ],
  webServer: {
    command: 'uv run --extra dev --extra services python tests/page_app.py',
    cwd: '..',
    env: { LOG_LEVEL: 'ERROR' }, // otherwise its log hides the test results
    url: `${address}/health`,
    reuseExistingServer: true, // the one from `./juena page-test --serve`
    timeout: 120_000,
  },
});
