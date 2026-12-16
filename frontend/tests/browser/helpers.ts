import AxeBuilder from '@axe-core/playwright';
import { expect, type APIRequestContext, type Page } from '@playwright/test';

const ORIGIN = 'http://localhost:19624';
const SERVICE = 'http://127.0.0.1:19625';
const KEY = '/auth/me/credentials/blablador';

/** The stand-in for Blablador (tests/page_app.py) accepts any key. */
export async function saveKey(request: APIRequestContext) {
  const answer = await request.put(KEY, { headers: { Origin: ORIGIN }, data: { key: 'page-test-key', endpoint: SERVICE } });
  expect(answer.ok()).toBe(true);
}
export const removeKey = (request: APIRequestContext) => request.delete(`${KEY}?endpoint=${encodeURIComponent(SERVICE)}`, { headers: { Origin: ORIGIN } });

export const box = (page: Page) => page.getByRole('textbox', { name: 'Message' });

/** Opens an empty chat and sends the first question. */
export async function ask(page: Page, question: string) {
  await page.goto('');
  await send(page, question);
}
export async function send(page: Page, question: string) {
  await box(page).fill(question);
  await box(page).press('Enter');
}
export const answers = (page: Page) => page.locator('.answer');
export const ready = (page: Page) => expect(page.getByRole('status').filter({ hasText: 'The answer is ready.' })).toBeAttached();

/** Automatic accessibility check of what is on screen now. */
export async function checkAccessibility(page: Page) {
  // Only the parts of the page scroll. If the page itself could, there would be two scroll bars side by side.
  expect(await page.evaluate(() => document.documentElement.scrollHeight - document.documentElement.clientHeight)).toBe(0);
  const { violations } = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice']).analyze();
  expect(violations.map(({ id, nodes }) => `${id}: ${nodes.map(node => node.target).join(' | ')}`)).toEqual([]);
}
