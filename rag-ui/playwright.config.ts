import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: './browser',
  use: { baseURL: 'http://127.0.0.1:4173', channel: process.env.PLAYWRIGHT_CHANNEL },
  webServer: { command: 'npm run preview -- --host 127.0.0.1 --strictPort', url: 'http://127.0.0.1:4173' },
});
