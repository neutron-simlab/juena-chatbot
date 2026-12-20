import { expect, test, type Page } from '@playwright/test';
import { ask, box, checkAccessibility, ready, removeKey, saveKey } from './helpers';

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

test.describe('including chats in the evaluations', () => {
  const ORIGIN = 'http://localhost:19624';
  // Off again for the other tests, which share this user.
  test.afterEach(async ({ request }) => {
    await request.put('/auth/me/evaluation', { headers: { Origin: ORIGIN }, data: { sharing: false } });
  });
  // A switch: Chromium has no built-in one, so this also proves the polyfill loaded.
  const sharing = (page: Page) => page.getByRole('switch', { name: 'Include my chats in JüNA’s evaluations' });
  /** What reached the Langfuse that tests/page_app.py plays. */
  const langfuse = async (page: Page) =>
    (await (await page.request.get('http://127.0.0.1:19625/langfuse-requests')).json()) as { method: string; path: string }[];

test('chats reach Langfuse only once turned on, and are deleted when turned off', async ({ page }) => {
  await page.goto('?page=profile');
  await expect(sharing(page)).not.toBeChecked();
  await expect(page.locator('.sharing .note')).toHaveText('Off');
  await sharing(page).check();
  await expect(page.locator('.sharing [role=status]')).toHaveText('Turned on. It applies from your next message.');
  await expect(page.locator('.sharing .note')).toHaveText(/^On since \d{1,2} \w{3} \d{4}$/);
  await checkAccessibility(page);
  await page.reload();
  await expect(sharing(page)).toBeChecked();

  const before = (await langfuse(page)).length;
  await ask(page, 'What is a micelle?');
  await ready(page);
  await expect.poll(async () => (await langfuse(page)).slice(before).some(({ path }) => path === 'otel/v1/traces'),
    { timeout: 15_000 }).toBe(true);

  await page.goto('?page=profile');
  await sharing(page).uncheck();
  await expect(page.locator('.sharing [role=status]')).toHaveText('Turned off. Your existing records are being deleted.');
  await expect(page.locator('.sharing .note')).toHaveText('Off');
  await expect.poll(async () => (await langfuse(page)).some(({ method, path }) => method === 'DELETE' && path === 'traces'))
    .toBe(true);
});

test('dragging the switch saves the setting too', async ({ page }) => {
  await page.goto('?page=profile');
  await expect(sharing(page)).toBeVisible(); // drawn by the polyfill, at its final size
  await sharing(page).scrollIntoViewIfNeeded();
  const box = (await sharing(page).boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.25, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.9, box.y + box.height / 2, { steps: 5 });
  await page.mouse.up();
  await expect(page.locator('.sharing [role=status]')).toHaveText('Turned on. It applies from your next message.');
  await expect(sharing(page)).toBeChecked();
  await page.reload();
  await expect(sharing(page)).toBeChecked();
});

test('when saving fails, the switch goes back and says why', async ({ page }) => {
  await page.route('**/auth/me/evaluation', route => route.fulfill({ status: 503 }));
  await page.goto('?page=profile');
  await sharing(page).check();
  await expect(page.getByRole('alert')).toHaveText('JüNA answered with error 503.');
  await expect(sharing(page)).not.toBeChecked();
  await expect(page.locator('.sharing .note')).toHaveText('Off');
  await checkAccessibility(page);
});
});
