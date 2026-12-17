import { expect, test, type Page } from '@playwright/test';
import { box, checkAccessibility } from './helpers';

// The development sign-in is an administrator. Emails go to a local mail
// server, and the stand-in for Blablador (tests/page_app.py) lists them.

const emails = async (page: Page): Promise<{ to: string[]; from: string; subject: string; text: string }[]> =>
  (await page.request.get('http://127.0.0.1:19625/emails')).json();
const status = (page: Page, text: string | RegExp) => page.getByRole('status').filter({ hasText: text });
const alert = (page: Page) => page.getByRole('alert');

test('an administrator sets up email, tests it, and sends an announcement', async ({ page }) => {
  await page.goto('');
  await page.getByRole('button', { name: 'Local Developer' }).click();
  await page.getByRole('menuitem', { name: 'Administration' }).or(page.getByRole('button', { name: 'Administration' })).click();
  await expect(page.getByRole('heading', { name: 'Administration' })).toBeFocused();
  expect(new URL(page.url()).search).toBe('?page=admin');

  // The FZJ server is suggested. Nothing can be announced before the settings are saved.
  await expect(page.getByLabel('Mail server')).toHaveValue('mail.fz-juelich.de');
  await expect(page.getByLabel('Port')).toHaveValue('25');
  await expect(page.getByText('Save the email settings first.')).toBeVisible();
  await checkAccessibility(page);

  // A sender outside FZJ does not leave the page.
  const sender = page.getByLabel('Sender address');
  await page.getByLabel('Administrator email').fill('admin@fz-juelich.de,second@fz-juelich.de');
  await sender.fill('juena@example.org');
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(sender).toBeFocused();
  expect(await sender.evaluate((field: HTMLInputElement) => field.validity.patternMismatch)).toBe(true);

  // Settings that reach no server are saved, and the page says what is wrong.
  await sender.fill('juena@fz-juelich.de');
  await page.getByLabel('Mail server').fill('localhost');
  await page.getByLabel('Port').fill('19628');
  await page.getByRole('button', { name: 'Save and send a test email' }).click();
  await expect(alert(page)).toHaveText('The test email was not sent. The mail server cannot be reached (localhost, port 19628).');
  await expect(status(page, 'The settings were saved.')).toBeVisible();

  await page.getByLabel('Port').fill('19627');
  await page.getByRole('button', { name: 'Save and send a test email' }).click();
  await expect(status(page, 'a test email was sent to admin@fz-juelich.de, second@fz-juelich.de.')).toBeVisible();
  await expect(alert(page)).toBeHidden();
  expect((await emails(page)).at(-1)).toMatchObject({
    to: ['admin@fz-juelich.de', 'second@fz-juelich.de'], from: 'JüNA <juena@fz-juelich.de>', subject: 'Test email from JüNA' });

  await page.getByLabel('Subject').fill('Maintenance on Friday');
  await page.getByLabel('Message').fill('JüNA is off from 8 to 9.\n\nYour JüNA team');
  await page.getByRole('button', { name: 'Send to 1 user' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Cancel' }).click();
  const before = (await emails(page)).length;
  await expect(page.getByLabel('Subject')).toHaveValue('Maintenance on Friday');
  await page.getByRole('button', { name: 'Send to 1 user' }).click();
  await checkAccessibility(page);
  await page.getByRole('dialog').getByRole('button', { name: 'Send' }).click();
  await expect(status(page, 'The announcement was sent to 1 user.')).toBeVisible();
  await expect(page.getByLabel('Subject')).toHaveValue('');
  const sent = await emails(page);
  expect(sent).toHaveLength(before + 1);
  expect(sent.at(-1)).toMatchObject({ to: ['dev@localhost'], subject: 'Maintenance on Friday' });
  expect(sent.at(-1)!.text).toContain('JüNA is off from 8 to 9.');
  await checkAccessibility(page);

  // Everything is still there after a reload, and a change is kept.
  await page.getByLabel('someone signs in for the first time').uncheck();
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(status(page, 'The settings were saved.')).toBeVisible();
  await page.reload();
  await expect(page.getByLabel('Port')).toHaveValue('19627');
  await expect(page.getByLabel('someone signs in for the first time')).not.toBeChecked();
  await expect(page.getByLabel('the server has a problem')).toBeChecked();
});

test('everybody else does not see the page', async ({ page }) => {
  await page.route('**/auth/me', async route => {
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: { ...await answer.json(), is_admin: false } });
  });
  await page.goto('?page=admin');
  await expect(box(page)).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Administration' })).toBeHidden();
  await page.getByRole('button', { name: 'Local Developer' }).click();
  await expect(page.getByText('My profile')).toBeVisible();
  await expect(page.getByText('Administration')).toBeHidden();
});
