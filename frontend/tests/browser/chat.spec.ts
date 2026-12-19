import { expect, test } from '@playwright/test';
import { answers, ask, box, checkAccessibility, ready, send } from './helpers';

// The word in square brackets tells the stand-in for Blablador what to do (tests/page_app.py).

test('an answer with many formulas, also after a reload', async ({ page }) => {
  await ask(page, '[formulas] How does $I(q)$ follow?');
  await expect(page.getByRole('button', { name: 'Stop' })).toBeVisible();
  await ready(page);
  const answer = answers(page);
  expect(await answer.locator('.katex').count()).toBeGreaterThan(30);
  await expect(page.locator('.broken-formula, .katex-error')).toHaveCount(0);
  await expect(answer.getByRole('table')).toBeVisible();
  await expect(page.locator('.asked .katex')).toBeVisible();
  const line = await answer.locator('hr').boundingBox(), whole = await answer.boundingBox();
  expect(line!.width).toBeCloseTo(whole!.width, 0); // a dividing line, not a dot
  await checkAccessibility(page);

  const before = await answer.innerText();
  await page.reload();
  await expect(answer).toBeVisible();
  expect(await answer.innerText()).toBe(before);
});

test('without web search, the message box and the answer say so', async ({ page }) => {
  await ask(page, '[memory] Does the LCST go up or down?');
  await ready(page);
  const note = page.getByText('Not checked on the web. Verify values and papers before you use them.');
  await expect(note).toBeVisible();
  await checkAccessibility(page);
  await page.reload();
  await expect(note).toBeVisible();

  await send(page, 'A question without research');
  await ready(page);
  await expect(answers(page)).toHaveCount(2);
  await expect(note).toHaveCount(1);

  await page.getByRole('button', { name: 'Add a Tavily key' }).click();
  await expect(page.getByRole('heading', { name: 'My profile' })).toBeFocused();
});

test('conversations answer at the same time and keep their own text', async ({ page }) => {
  await ask(page, '[wait 4] a long search');
  await expect(page).toHaveURL(/thread=/);
  const slow = new URL(page.url()).searchParams.get('thread')!.slice(0, 8);
  await page.getByRole('button', { name: 'New chat' }).click();
  await send(page, '[ask] which model');
  await expect(page.getByRole('heading', { name: 'JüNA needs your answer' })).toBeVisible();
  await page.getByRole('button', { name: 'New chat' }).click();
  await box(page).fill('not sent yet');

  const sidebar = page.getByRole('navigation', { name: 'Conversations' });
  await expect(sidebar.getByRole('button', { name: `Chat ${slow} JüNA is working` })).toBeVisible();
  await expect(sidebar.getByRole('button', { name: /JüNA needs your answer$/ })).toBeVisible();
  await checkAccessibility(page);
  await sidebar.getByRole('button', { name: `Chat ${slow} New answer` }).click({ timeout: 10_000 });
  await expect(answers(page)).toContainText('Done.');
  await expect(sidebar.getByText('New answer')).toHaveCount(0);

  await page.goBack();
  await expect(box(page)).toHaveValue('not sent yet');
});

test('a conversation gets a name once it has a topic, and keeps the one the user gives it', async ({ page }) => {
  const sidebar = page.getByRole('navigation', { name: 'Conversations' });
  const asked: string[] = [];
  page.on('request', request => { if (request.url().endsWith('/name')) asked.push(request.url()); });
  const answered = page.waitForResponse(response => response.url().endsWith('/name'));
  await ask(page, 'hi');
  expect(await (await answered).json()).toEqual({ named: false });
  const id = new URL(page.url()).searchParams.get('thread')!.slice(0, 8);
  await expect(sidebar.getByRole('button', { name: `Chat ${id}`, exact: true })).toBeVisible();

  await send(page, '[topic] How large are these micelles?');
  await expect(page.getByRole('heading', { name: 'Size of micelles' })).toBeVisible();
  await expect(sidebar.locator('[aria-current=page]')).toHaveText('Size of micelles');

  await page.request.patch(`/chats/${new URL(page.url()).searchParams.get('thread')}`, { data: { title: 'My micelles' }, headers: { Origin: new URL(page.url()).origin } });
  await page.reload();
  await send(page, '[topic] And in heavy water?');
  await expect(answers(page)).toHaveCount(3);
  await ready(page);
  await expect(page.getByRole('heading', { name: 'My micelles' })).toBeVisible();
  expect(asked).toHaveLength(2); // not again for a conversation that has a name
});

test('a group of conversations folds, and the browser remembers it', async ({ page }) => {
  type Listed = { thread_id: string };
  const others = (await (await page.request.get('/chats?limit=100')).json() as Listed[]).map(chat => chat.thread_id);
  await ask(page, 'a question from January');
  await ready(page);
  const old = new URL(page.url()).searchParams.get('thread')!;
  // The real list without the conversations of other tests, and with this one moved to an earlier day.
  await page.route('**/chats?*', async route => {
    const response = await route.fetch();
    const chats = (await response.json() as Listed[]).filter(chat => !others.includes(chat.thread_id));
    await route.fulfill({ response, json: chats.map(chat => chat.thread_id === old ? { ...chat, updated_at: '2026-01-05T10:00:00Z' } : chat) });
  });
  const sidebar = page.getByRole('navigation', { name: 'Conversations' });
  const earlier = sidebar.getByText('Earlier (1)'), today = sidebar.getByText(/^Today/), chat = sidebar.getByRole('button', { name: `Chat ${old.slice(0, 8)}`, exact: true });

  await page.goto('');
  await expect(chat).toBeVisible(); // nothing from today yet, so the list would look empty
  await send(page, 'a question from today');
  await ready(page);
  await page.reload();
  await expect(earlier).toBeVisible();
  await expect(chat).toBeHidden();
  await checkAccessibility(page);
  // The browser tells the page about a fold a moment later.
  const kept = () => expect.poll(() => page.evaluate(() => localStorage.getItem('chats-Earlier')));
  await earlier.click();
  await expect(chat).toBeVisible();
  await checkAccessibility(page);
  await kept().toBe('open');
  await page.reload();
  await expect(chat).toBeVisible();
  await earlier.press('Enter');
  await expect(chat).toBeHidden();
  await kept().toBe('folded');
  await page.reload();
  await expect(earlier).toBeVisible();
  await expect(chat).toBeHidden();

  // A folded group still says what happens in it.
  await today.click();
  await page.getByRole('button', { name: 'New chat' }).click();
  await send(page, '[wait 3] a long search');
  await expect(today).toContainText('JüNA is working');
  await page.getByRole('button', { name: 'New chat' }).click();
  await expect(today).toContainText('New answer', { timeout: 10_000 });

  // The conversation in the address is never out of sight, and that is not taken for a choice.
  await page.goto(`?thread=${old}`);
  await expect(chat).toBeVisible();
  await page.goto('');
  await expect(earlier).toBeVisible();
  await expect(chat).toBeHidden();
});

test('a fifth answer has to wait, and Stop still works', async ({ page }) => {
  await page.goto('');
  for (const number of [1, 2, 3, 4]) {
    await send(page, `[wait 60] search ${number}`);
    await expect(page.getByText('wait(60)').first()).toBeVisible();
    await page.getByRole('button', { name: 'New chat' }).click();
  }
  await send(page, 'one more');
  await expect(page.getByRole('alert')).toContainText('4 other conversations are still being answered');
  await expect(box(page)).toHaveValue('one more');
  for (const _ of [1, 2, 3, 4]) {
    await page.getByRole('button', { name: /JüNA is working$/ }).first().click();
    await page.getByRole('button', { name: 'Stop' }).click();
    await expect(page.getByText('You stopped this answer.')).toBeVisible();
  }
});

test('a question is answered with one click', async ({ page }) => {
  await ask(page, '[ask] which model');
  await expect(page.locator('.question .katex')).toBeVisible();
  await expect(box(page)).toBeHidden();
  await checkAccessibility(page);
  // The question is kept by the API, so it is still there after a reload.
  await page.reload();
  await page.getByRole('button', { name: 'Cylinder' }).click();
  await expect(answers(page)).toContainText('Cylinder');
  await expect(box(page)).toBeVisible();
  // Question and answer stay in the conversation, also after a reload.
  for (const _ of ['live', 'stored']) {
    const answered = page.locator('.answered');
    await expect(answered).toHaveCount(1);
    await expect(answered).toContainText('of a sphere or of a cylinder?');
    await expect(answered.locator('.asked')).toContainText('Cylinder');
    await checkAccessibility(page);
    await page.reload();
  }
});

test('Stop ends the answer, and the next question works', async ({ page }) => {
  await ask(page, '[wait 60] a very long search');
  await expect(page.getByText('wait(60)').first()).toBeVisible();
  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(page.getByText('You stopped this answer.')).toBeVisible();
  // The API refuses a second question while the first still runs.
  await send(page, '[wait 1] another one');
  await expect(answers(page)).toContainText('Done.');
});

test('two specialists at once: each folds its own steps, and Stop leaves none running', async ({ page }) => {
  await ask(page, '[specialists] Find the paper and the code');
  const activity = page.locator('.activity');
  const summary = activity.locator(':scope > summary');
  const specialist = (name: string) => activity.getByRole('listitem').filter({ hasText: `Ask the ${name}` });
  // Folded, each specialist is one line: how many steps, and the latest. A server that has just
  // started can take a few seconds more for the first step.
  for (const name of ['neutron research specialist', 'software specialist']) {
    await expect(specialist(name).locator('.fold > summary')).toHaveText(/^1 step\b.*List \/$/, { timeout: 15_000 });
    await expect(specialist(name).locator('.fold > ol')).toBeHidden();
  }
  const fold = specialist('software specialist').locator('.fold');
  await fold.locator('summary').click();
  await expect(fold.getByRole('listitem')).toContainText(['List /']);
  await checkAccessibility(page);
  // Closed, the panel still says what each specialist is doing.
  await summary.click();
  await expect(activity).not.toHaveAttribute('open');
  await expect(summary).toContainText('Neutron research specialist: List /');
  await expect(summary).toContainText('Software specialist: List /');

  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(page.getByText('You stopped this answer.')).toBeVisible();
  await expect(activity.locator('.spin')).toHaveCount(0);
  await expect(activity.locator('li[data-state="unfinished"]')).toHaveCount(2);
});

test('guidance reaches a running answer', async ({ page }) => {
  await ask(page, '[wait 3] a search');
  await expect(page.getByText('wait(3)').first()).toBeVisible();
  const guide = page.getByRole('textbox', { name: 'Guide JüNA while it works' });
  await guide.fill('use only open data');
  await guide.press('Enter');
  await expect(page.getByText('Guidance received')).toBeVisible();
  await expect(guide).toHaveValue('');
  await expect(page.getByText('Guidance applied')).toBeVisible();
  await expect(answers(page)).toContainText('I followed your guidance: use only open data');
});

test('a plot and its files can be seen and saved', async ({ page }) => {
  await ask(page, '[plot] fit my curve');
  for (const _ of ['live', 'stored']) {
    const plot = page.getByRole('img', { name: 'Fitted curve' });
    await expect(plot).toBeVisible();
    await expect.poll(() => plot.evaluate((image: HTMLImageElement) => image.naturalWidth)).toBe(640);
    await expect(page.getByText('Execution details (1 file)')).toBeVisible();
    const download = page.waitForEvent('download');
    await page.getByRole('link', { name: 'fit.csv' }).click();
    expect((await download).suggestedFilename()).toBe('fit.csv');
    await page.reload();
  }
});

test('a failed answer says why and can be tried again', async ({ page }) => {
  await ask(page, '[fail] please');
  // JüNA tries again by itself for about 15 seconds before it gives up.
  await expect(page.getByRole('alert')).toContainText('Blablador rejected your key', { timeout: 25_000 });
  await checkAccessibility(page);
  await page.getByRole('button', { name: 'Try again' }).click();
  await expect(page.locator('.asked')).toHaveCount(2);
});

test('a lost connection keeps the question and its file', async ({ page }) => {
  await page.goto('');
  await page.route('**/juena/stream*', route => route.abort());
  await page.locator('input[type=file]').setInputFiles({ name: 'curve.dat', mimeType: 'text/plain', buffer: Buffer.from('0.05 812\n') });
  await send(page, '[files] what is in it');
  await expect(page.getByRole('alert')).toContainText('The connection was lost');
  await page.unroute('**/juena/stream*');
  await page.getByRole('button', { name: 'Try again' }).click();
  await expect(answers(page)).toContainText('/workspace/uploads/curve.dat');
  await expect(page.locator('.asked')).toHaveCount(1);
});

test('files are chosen from the menu and checked before sending', async ({ page }) => {
  await page.goto('');
  await page.getByRole('button', { name: 'Add a file' }).click();
  await checkAccessibility(page);
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('menuitem', { name: /Add files or code/ }).or(page.getByRole('button', { name: /Add files or code/ })).click();
  await (await chooser).setFiles({ name: 'movie.mp4', mimeType: 'video/mp4', buffer: Buffer.from('x') });
  await expect(page.getByRole('alert')).toContainText('JüNA cannot read this type of file: movie.mp4');
  await page.getByRole('button', { name: 'Remove movie.mp4' }).click();
  await expect(page.getByRole('alert')).toBeHidden();
});

test('the message box: new lines, the character limit and Asian input', async ({ page }) => {
  await page.goto('');
  await box(page).fill('first');
  await box(page).press('Shift+Enter');
  await page.keyboard.type('second');
  await expect(box(page)).toHaveValue('first\nsecond');
  // Enter that confirms a word of Asian input must not send the message.
  await box(page).dispatchEvent('keydown', { key: 'Enter', keyCode: 229, bubbles: true });
  await expect(page.getByRole('heading', { name: 'What are you working on?' })).toBeVisible();
  await box(page).fill('x'.repeat(4001));
  await expect(page.getByRole('alert')).toContainText('4,001 characters');
  await expect(page.getByRole('button', { name: 'Send' })).toBeDisabled();
});

test('the browser asks before a running answer is closed', async ({ page }) => {
  await ask(page, '[wait 3] a search');
  await expect(page.getByText('wait(3)').first()).toBeVisible();
  const question = page.waitForEvent('dialog');
  await page.close({ runBeforeUnload: true });
  const dialog = await question;
  expect(dialog.type()).toBe('beforeunload');
  await dialog.accept();
});

test('thinking level and model are sent with the question', async ({ page }) => {
  await page.goto('');
  await page.getByRole('button', { name: /Thinking level and model/ }).click();
  await page.getByText('Deep', { exact: true }).click();
  await checkAccessibility(page);
  await page.keyboard.press('Escape');
  const sent = page.waitForRequest('**/juena/stream');
  await send(page, 'hello');
  expect((await sent).postDataJSON()).toMatchObject({ level: 'deep', provider: 'blablador' });
  await ready(page);
});

test('an unknown conversation opens a new chat and says so', async ({ page }) => {
  await page.goto('?thread=22222222-2222-4222-8222-222222222222');
  await expect(page.getByRole('heading', { name: 'What are you working on?' })).toBeVisible();
  await expect(page.getByRole('alert')).toBeVisible();
});

test.describe('on a phone', () => {
  test.use({ viewport: { width: 375, height: 740 }, hasTouch: true, isMobile: true });

  test('nothing is wider than the screen', async ({ page }) => {
    await ask(page, '[formulas] many formulas');
    await ready(page);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
    await checkAccessibility(page);
    await page.getByRole('button', { name: 'Open menu' }).click();
    await expect(page.getByRole('navigation', { name: 'Conversations' })).toBeVisible();
    await checkAccessibility(page);
  });
});

test.describe('in dark mode', () => {
  test.use({ colorScheme: 'dark' });

  test('everything stays readable', async ({ page }) => {
    await ask(page, '[ask] which model');
    await expect(page.getByRole('heading', { name: 'JüNA needs your answer' })).toBeVisible();
    await checkAccessibility(page);
    await page.getByRole('button', { name: 'New chat' }).click();
    await send(page, '[plot] and a plot');
    await ready(page);
    await checkAccessibility(page);
  });
});
