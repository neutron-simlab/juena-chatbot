import { expect, test, type Locator, type Page } from '@playwright/test';
import { answers, box, checkAccessibility, ready, send } from './helpers';

// Uploads land in /workspace/uploads, as they do with the sandbox. The window of
// these tests is wide enough for the files to sit beside the conversation.

const NOTES = '# Notes\n\nThe radius is $R = 46.9\\ \\text{Å}$.\n';

/** A new conversation with two uploaded files. */
async function withFiles(page: Page) {
  await page.goto('');
  await page.locator('input[type=file]').setInputFiles([
    { name: 'notes.md', mimeType: 'text/markdown', buffer: Buffer.from(NOTES) },
    { name: 'scan.csv', mimeType: 'text/csv', buffer: Buffer.from('q,I\n0.01,100\n') },
  ]);
  await send(page, '[files] what is in them');
  await ready(page);
  return page.getByRole('complementary', { name: 'Files' });
}

test('the files of a conversation can be browsed, read, saved and named in a message', async ({ page }) => {
  const files = await withFiles(page);
  await files.getByRole('button', { name: 'workspace' }).click();
  await files.getByRole('button', { name: '.scratch' }).click();
  await expect(files.getByText('JüNA deletes its helper scripts after each answer.')).toBeVisible();
  await files.getByRole('button', { name: 'workspace' }).click();
  await files.getByRole('button', { name: 'uploads' }).click();
  const crumbs = files.getByRole('navigation', { name: 'Folder' }).getByRole('button');
  await expect(crumbs).toHaveText(['All files', 'workspace', 'uploads']);
  await expect(crumbs.last()).toBeFocused();
  await expect(files.getByRole('button', { name: 'uploads' })).toHaveCount(1);
  await checkAccessibility(page);

  await files.getByRole('button', { name: /^scan\.csv/ }).click();
  await expect(files.getByRole('heading', { name: 'scan.csv' })).toBeFocused();
  await expect(files.getByLabel('Text of scan.csv')).toHaveText('q,I\n0.01,100\n');
  const download = page.waitForEvent('download');
  await files.getByRole('link', { name: 'Download' }).click();
  expect((await download).suggestedFilename()).toBe('scan.csv');

  await files.getByRole('button', { name: 'Back to the folder' }).click();
  await files.getByRole('button', { name: /^notes\.md/ }).click();
  await expect(files.locator('.answer .katex')).toBeVisible(); // drawn like an answer
  await checkAccessibility(page);

  await files.getByRole('button', { name: 'Ask about this file' }).click();
  await expect(box(page)).toHaveValue('Please look at `/workspace/uploads/notes.md`: ');
  await expect(box(page)).toBeFocused();
});

test('a file sent later appears in the open folder', async ({ page }) => {
  const files = await withFiles(page);
  await files.getByRole('button', { name: 'workspace' }).click();
  await files.getByRole('button', { name: 'uploads' }).click();
  await expect(files.locator('.entries li')).toHaveCount(2);
  await page.locator('input[type=file]').setInputFiles({ name: 'more.dat', mimeType: 'text/plain', buffer: Buffer.from('1 2\n') });
  await send(page, '[files] and this one');
  await expect(answers(page).last()).toContainText('/workspace/uploads/more.dat');
  await expect(files.getByRole('button', { name: /^more\.dat/ })).toBeVisible();
});

/** Opens an uploaded file in the files panel. */
async function openUpload(files: Locator, name: string) {
  await files.getByRole('button', { name: 'workspace' }).click();
  await files.getByRole('button', { name: 'uploads' }).click();
  await files.getByRole('button', { name: new RegExp(`^${name.replace('.', '\\.')}`) }).click();
}

/** Starts editing the open file and replaces its whole text. */
async function rewrite(page: Page, files: Locator, text: string) {
  await files.getByRole('button', { name: 'Edit' }).click();
  await expect(files.getByRole('textbox', { name: /Text of/ })).toBeFocused();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(text);
}

test('a file can be edited and saved, and the keyboard can leave the editor', async ({ page }) => {
  const files = await withFiles(page);
  await openUpload(files, 'scan.csv');
  await rewrite(page, files, 'q,I\n0.01,90\n');
  await checkAccessibility(page);
  await page.keyboard.press('Escape'); // Tab indents inside the editor; Escape gives the keyboard back.
  await page.keyboard.press('Tab');
  await expect(files.getByRole('button', { name: 'Save' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(files.getByRole('status').filter({ hasText: 'Saved.' })).toBeVisible();
  await expect(files.getByLabel('Text of scan.csv')).toHaveText('q,I\n0.01,90\n');
  await page.reload();
  await openUpload(files, 'scan.csv');
  await expect(files.getByLabel('Text of scan.csv')).toHaveText('q,I\n0.01,90\n');
});

test('a file changed meanwhile is not overwritten', async ({ page }) => {
  const files = await withFiles(page);
  await openUpload(files, 'scan.csv');
  await rewrite(page, files, 'mine\n');

  const other = await page.context().newPage();
  await other.goto(page.url());
  const theirs = other.getByRole('complementary', { name: 'Files' });
  await openUpload(theirs, 'scan.csv');
  await rewrite(other, theirs, 'theirs\n');
  await theirs.getByRole('button', { name: 'Save' }).click();
  await expect(theirs.getByLabel('Text of scan.csv')).toHaveText('theirs\n');

  await files.getByRole('button', { name: 'Save' }).click();
  await expect(files.getByRole('alert')).toContainText('This file changed after you started editing it');
  await checkAccessibility(page);
  await files.getByRole('button', { name: 'Load the new version' }).click();
  await expect(files.getByLabel('Text of scan.csv')).toHaveText('theirs\n');
});

test('unsaved changes are kept until they are discarded', async ({ page }) => {
  const files = await withFiles(page);
  await openUpload(files, 'scan.csv');
  await rewrite(page, files, 'draft\n');
  await files.getByRole('button', { name: 'Back to the folder' }).click();
  await expect(files.getByRole('button', { name: /^scan\.csv/ })).toContainText('not saved');
  await files.getByRole('button', { name: /^scan\.csv/ }).click();
  await expect(files.getByRole('heading', { name: 'scan.csv' })).toBeFocused();
  await expect(files.locator('.ace_content')).toHaveText('draft');

  const question = page.waitForEvent('dialog');
  await page.close({ runBeforeUnload: true });
  const dialog = await question;
  expect(dialog.type()).toBe('beforeunload');
  await dialog.dismiss(); // stay on the page

  await files.getByRole('button', { name: 'Cancel' }).click();
  const discard = page.getByRole('dialog', { name: 'Discard your changes?' });
  await discard.getByRole('button', { name: 'Discard changes' }).click();
  await expect(files.getByLabel('Text of scan.csv')).toHaveText('q,I\n0.01,100\n');
});

test.describe('typing @ in the message box', () => {
  // The test server has no sandbox. `analysis` is what it answers with when there is one.
  test.beforeEach(({ page }) => page.route('**/ui-config', async route => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...await response.json(), analysis: true } });
  }));
  const questions = (page: Page) => page.locator('.asked');
  const options = (page: Page) => page.getByRole('listbox', { name: 'Files of this conversation' }).getByRole('option');

  test('a file is found and named with the keyboard', async ({ page }) => {
    await withFiles(page);
    await box(page).pressSequentially('Compare @');
    await expect(options(page)).toHaveCount(2);
    await expect(options(page).first()).toHaveAttribute('aria-selected', 'true');
    await checkAccessibility(page);
    await box(page).press('ArrowDown');
    await expect(options(page).last()).toHaveAttribute('aria-selected', 'true');
    await expect(box(page)).toHaveAttribute('aria-activedescendant', (await options(page).last().getAttribute('id'))!);
    await box(page).press('ArrowDown');
    await expect(options(page).first()).toHaveAttribute('aria-selected', 'true');

    await box(page).pressSequentially('SCAN');
    await expect(options(page)).toHaveText(['scan.csvuploads']);
    await box(page).press('Enter');
    await expect(box(page)).toHaveValue('Compare @scan.csv ');
    await expect(options(page)).toHaveCount(0);
    await expect(answers(page)).toHaveCount(1); // not sent

    await box(page).press('Home');
    await box(page).pressSequentially('@no');
    await expect(options(page)).toHaveText(['notes.mduploads']);
    await box(page).press('Tab');
    await box(page).pressSequentially('and '); // the cursor stands behind the name
    await expect(box(page)).toHaveValue('@notes.md and Compare @scan.csv ');
    await box(page).press('Enter');
    await expect(questions(page).last()).toContainText('@notes.md and Compare @scan.csv');
  });

  test('Escape and a name nobody knows leave the message as it is', async ({ page }) => {
    await withFiles(page);
    await box(page).pressSequentially('Write to me@example.org');
    await expect(page.locator('.mentions')).toHaveCount(0);
    await box(page).pressSequentially(' @s');
    await expect(options(page)).not.toHaveCount(0);
    await box(page).press('Escape');
    await box(page).pressSequentially('c');
    await expect(page.locator('.mentions')).toHaveCount(0);
    await box(page).press('Enter');
    await expect(questions(page).last()).toContainText('Write to me@example.org @sc');
    await ready(page);

    await box(page).pressSequentially('Ask @nobody');
    await expect(page.getByRole('status').filter({ hasText: 'No file matches “nobody”.' })).toBeVisible();
    await box(page).press('Enter');
    await expect(questions(page).last()).toContainText('Ask @nobody');
  });

  test('Enter and Tab wait until the files are listed', async ({ page }) => {
    await withFiles(page);
    let answer = () => {};
    const waiting = new Promise<void>(resolve => { answer = resolve; });
    await page.route(/filesystem\?path=%2Fworkspace/, async route => { await waiting; await route.continue(); });
    await box(page).pressSequentially('@scan');
    await expect(page.getByText('Looking for files…')).toBeVisible();
    await box(page).press('Enter');
    await expect(box(page)).toHaveValue('@scan');
    await box(page).press('Tab');
    await expect(box(page)).toBeFocused();
    answer();
    await expect(options(page)).toHaveCount(1);
  });

  test('a new conversation has no files yet', async ({ page }) => {
    await page.goto('');
    await box(page).pressSequentially('@');
    await expect(page.getByRole('status').filter({ hasText: 'No files in this conversation yet.' })).toBeVisible();
    await checkAccessibility(page);
  });

  test.describe('on a phone', () => {
    test.use({ viewport: { width: 375, height: 560 }, hasTouch: true, isMobile: true });
    test('a tap picks the file and the box keeps the cursor', async ({ page }) => {
      await withFiles(page);
      await box(page).pressSequentially('@');
      await expect(options(page)).toHaveCount(2);
      expect((await page.locator('.mentions').boundingBox())!.y).toBeGreaterThan(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
      await checkAccessibility(page);
      await options(page).filter({ hasText: 'scan.csv' }).tap();
      await expect(box(page)).toHaveValue('@scan.csv ');
      await expect(box(page)).toBeFocused();
    });
  });
});

test('without analysis an @ opens no list', async ({ page }) => {
  await withFiles(page);
  await box(page).pressSequentially('@scan');
  await expect(page.locator('.mentions')).toHaveCount(0);
});

test('a new conversation shows no files panel until it has a question', async ({ page }) => {
  await page.goto('');
  await expect(page.getByRole('complementary', { name: 'Files' })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Files' })).toHaveCount(0);
});

test.describe('on a phone', () => {
  test.use({ viewport: { width: 375, height: 740 }, hasTouch: true, isMobile: true });

  test('the files open as a drawer, and asking closes it', async ({ page }) => {
    await withFiles(page);
    const toggle = page.getByRole('button', { name: 'Files', exact: true });
    await expect(toggle).toHaveAttribute('aria-expanded', 'false');
    await toggle.click();
    const drawer = page.getByRole('dialog', { name: 'Files' });
    await drawer.getByRole('button', { name: 'workspace' }).click();
    await drawer.getByRole('button', { name: 'uploads' }).click();
    await drawer.getByRole('button', { name: /^notes\.md/ }).click();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
    await checkAccessibility(page);
    await drawer.getByRole('button', { name: 'Ask about this file' }).click();
    await expect(drawer).toBeHidden();
    await expect(box(page)).toHaveValue('Please look at `/workspace/uploads/notes.md`: ');
  });
});
