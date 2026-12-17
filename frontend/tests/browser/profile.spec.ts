import { expect, test, type Page } from '@playwright/test';
import { box, checkAccessibility, removeKey, saveKey } from './helpers';

// The stand-in for Blablador (tests/page_app.py) also plays Blablador's key
// service, with an approval page, and checks Tavily keys.

/** Starts the approval in an empty chat without a key, and returns Blablador's page. */
async function startApproval(page: Page) {
  await page.goto('');
  await removeKey(page.request);
  await page.reload();
  await page.getByRole('button', { name: 'Connect Blablador' }).click();
  const code = await page.locator('.approval-code').textContent();
  expect(code).toMatch(/^[A-Z2-9]{4}-[A-Z2-9]{4}$/);
  const [blablador] = await Promise.all([page.waitForEvent('popup'), page.getByRole('link', { name: 'Open approval page' }).click()]);
  await expect(blablador.getByText(code!)).toBeVisible(); // the same code on both pages
  return blablador;
}

test.describe('connecting Blablador', () => {
  test.afterEach(({ page }) => saveKey(page.request)); // the other tests need a key

test('Blablador is connected by approval, without leaving the chat', async ({ page }) => {
  const blablador = await startApproval(page);
  await expect(page.locator('.approval-status')).toHaveText('Waiting for your approval. The request expires after 10 minutes.');
  await checkAccessibility(page);
  await blablador.getByRole('button', { name: 'Approve' }).click();
  await expect(box(page)).toBeVisible();
});

test('an approval in the same tab is picked up when the user comes back', async ({ page }) => {
  const blablador = await startApproval(page);
  const address = blablador.url();
  await blablador.close();
  await page.goto(address); // JüNA's page is gone now
  await page.getByRole('button', { name: 'Approve' }).click();
  await page.goto('');
  await expect(box(page)).toBeVisible();
  // It is remembered only until it ends.
  expect(await page.evaluate(() => sessionStorage.length)).toBe(0);
});

test('a declined approval says so, and can be started again', async ({ page }) => {
  const blablador = await startApproval(page);
  await blablador.getByRole('button', { name: 'Decline' }).click();
  await expect(page.locator('.approval-status')).toHaveText('The approval was declined. You can try again.');
  await page.getByRole('button', { name: 'Connect Blablador' }).click();
  await page.getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('button', { name: 'Connect Blablador' })).toBeVisible();
});
});

test.describe('signed out', () => {
  test.use({ storageState: { cookies: [], origins: [] } });
  test('signing in from another address of this server leads to the official one', async ({ page, baseURL }) => {
    await page.goto(baseURL!.replace('localhost', '127.0.0.1'));
    await page.getByRole('link', { name: 'Sign in' }).click();
    await expect(page.getByRole('heading', { name: 'What are you working on?' })).toBeVisible();
    expect(page.url()).toBe(baseURL);
  });
});

test('the profile opens from the account menu, and Back returns to the chat', async ({ page }) => {
  await page.goto('');
  await page.getByRole('button', { name: 'Local Developer' }).click();
  await page.getByRole('menuitem', { name: 'My profile', exact: true }).or(page.getByRole('button', { name: 'My profile', exact: true })).click();
  await expect(page.getByRole('heading', { name: 'My profile' })).toBeFocused();
  expect(new URL(page.url()).search).toBe('?page=profile');
  await page.goBack();
  await expect(page.getByRole('heading', { name: 'What are you working on?' })).toBeVisible();
  await page.goForward();
  await page.getByRole('button', { name: 'Back to chat' }).click();
  await expect(box(page)).toBeVisible();
});

test('a key is checked before it is saved, and removing it asks first', async ({ page }) => {
  await page.goto('?page=profile');
  const tavily = page.getByRole('listitem').filter({ has: page.getByRole('heading', { name: 'Tavily' }) });
  const field = tavily.getByLabel('Tavily API key');
  await tavily.getByText('Add key').click();

  await field.fill('refused-key');
  await field.press('Enter');
  await expect(tavily.locator('.problem')).toHaveText('Tavily rejected this key.');
  await expect(field).toHaveAttribute('aria-invalid', 'true');
  await expect(field).toBeFocused();
  await expect(field).toHaveValue(''); // a secret does not stay in the page
  await checkAccessibility(page);

  await field.fill('good-test-key');
  await tavily.getByRole('button', { name: 'Check and save' }).click();
  await expect(page.getByRole('status').filter({ hasText: 'Your Tavily key was checked and saved.' })).toBeVisible();
  await expect(tavily.getByText('Connected')).toBeVisible();
  await expect(field).toBeHidden();
  await page.getByRole('button', { name: 'Back to chat' }).click();
  await expect(box(page)).toBeVisible();
  await expect(page.getByText('Web search is off')).toBeHidden();
  await page.goBack();

  await tavily.getByRole('button', { name: 'Remove key' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Remove key' }).click();
  await expect(tavily.getByText('Not connected')).toBeVisible();
  await checkAccessibility(page);
});

test('the menu can be hidden, and stays hidden after a reload', async ({ page }) => {
  await page.goto('');
  const menu = page.getByRole('complementary', { name: 'Menu' });
  await page.getByRole('button', { name: 'Hide menu' }).press('Enter');
  await expect(menu).toBeHidden();
  await expect(page.getByRole('button', { name: 'Show menu' })).toBeFocused();
  await page.reload();
  await expect(box(page)).toBeVisible();
  await expect(menu).toBeHidden();
  await expect(page.getByRole('button', { name: 'New chat' })).toBeVisible();
  await checkAccessibility(page);
  await page.getByRole('button', { name: 'Show menu' }).press('Enter');
  await expect(menu).toBeVisible();
  await expect(page.getByRole('button', { name: 'Hide menu' })).toBeFocused();
});

test('light or dark stays chosen after a reload', async ({ page }) => {
  await page.goto('?page=profile');
  const scheme = () => page.evaluate(() => getComputedStyle(document.documentElement).colorScheme);
  const choice = (name: string | RegExp) => page.getByRole('radio', { name });
  await expect(choice('Same as my device (light now)')).toBeChecked();
  await page.getByText('Dark', { exact: true }).click(); // the round button itself is hidden behind its label
  await expect(choice('Dark')).toBeChecked();
  expect(await scheme()).toBe('dark');
  await checkAccessibility(page);
  await page.reload();
  expect(await scheme()).toBe('dark');
  await page.getByText(/Same as my device/).click();
  expect(await scheme()).toBe('light dark');
});
