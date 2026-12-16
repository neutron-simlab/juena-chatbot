import { expect, test as prepare } from '@playwright/test';
import { saveKey } from './helpers';

prepare('sign in and save a Blablador key', async ({ page }) => {
  await page.goto('');
  await page.getByRole('link', { name: 'Sign in' }).click();
  await expect(page.getByRole('heading', { name: 'What are you working on?' })).toBeVisible();
  await saveKey(page.request);
  await page.context().storageState({ path: 'test-results/signed-in.json' });
});
