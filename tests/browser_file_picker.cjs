// The @ picker in the real chat composer. Start the page first, from the repository root:
//   .venv/bin/python -m streamlit run tests/picker_browser_app.py --server.address 127.0.0.1 \
//     --server.port 19623 --server.headless true --browser.gatherUsageStats false
// then: NODE_PATH=../juena-core/frontend/filesystem/node_modules node tests/browser_file_picker.cjs
const { chromium } = require('@playwright/test');
const assert = require('node:assert/strict');

const UI = 'http://127.0.0.1:19623', API = 'http://127.0.0.1:19624';

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });
  const context = await browser.newContext();
  await context.addCookies([{ name: 'juena_session', value: 'picker-browser-cookie', url: API, httpOnly: true, sameSite: 'Lax' }]);
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  const input = page.getByRole('textbox', { name: 'Type your message here...' });
  const option = name => page.getByRole('option', { name: new RegExp('^' + name) });
  const label = name => page.locator('.st-key-juena-composer-files').getByRole('button', { name: new RegExp('^' + name) }).first();
  const caret = () => input.evaluate(box => [box.selectionStart, box.selectionEnd, document.activeElement === box]);
  try {
    await page.goto(UI);
    await input.waitFor({ timeout: 60000 });  // A cold page imports the agent stack first.

    // 1. Choose a file in the middle of a draft.
    await input.fill('fit  using a Gaussian');
    await input.press('Home');
    for (let i = 0; i < 4; i++) await input.press('ArrowRight');
    await input.pressSequentially('@sca');
    assert.equal(await input.inputValue(), 'fit @sca using a Gaussian', 'the token was typed mid-draft');
    await option('scan.csv').waitFor();
    await input.press('Enter');
    await label('scan.csv').waitFor();
    assert.equal(await input.inputValue(), 'fit using a Gaussian', 'choosing removed only the token');
    assert.deepEqual(await caret(), [4, 4, true], 'the caret stayed where the token was');
    await page.waitForTimeout(2500);  // The selection reruns the page.
    assert.equal(await input.inputValue(), 'fit using a Gaussian', 'the rerun kept the unsent draft');
    assert.deepEqual(await caret(), [4, 4, true], 'the rerun kept the caret and focus');
    assert.equal(await page.locator('[data-testid="stChatMessage"]').count(), 0, 'nothing was sent');
    await input.pressSequentially('@sca');
    await page.getByText('No file matches “sca”.', { exact: true }).waitFor();  // Already selected: no duplicate.
    await input.press('Escape');

    // 2. Switch chats while the listing is still pending.
    await input.fill('');
    await page.request.post(`${API}/test/hold/listing`);
    await input.pressSequentially('@sc');
    await page.getByText('Listing files…', { exact: true }).waitFor();
    await page.getByRole('combobox').first().click();
    await page.getByRole('option', { name: 'two', exact: true }).click();
    await page.locator('section[data-conversation="two"]').waitFor();
    await page.request.post(`${API}/test/release`);
    await page.waitForTimeout(1500);
    assert.equal(await option('scan.csv').count(), 0, 'old results are gone');
    assert.equal(await page.getByText('Listing files…', { exact: true }).count(), 0);
    assert.equal(await label('scan.csv').count(), 0, 'the other chat has its own selection');
    await input.fill('');
    await input.pressSequentially('@');
    await option('spectrum.dat').waitFor();
    assert.equal(await option('scan.csv').count(), 0);
    await input.press('Escape');

    // 3. A refresh clears the selection; the file can be added again with @.
    await page.getByRole('combobox').first().click();
    await page.getByRole('option', { name: 'one', exact: true }).click();
    await label('scan.csv').waitFor();
    await page.reload();
    await input.waitFor();
    assert.equal(await label('scan.csv').count(), 0);
    await input.pressSequentially('@sca');
    await option('scan.csv').waitFor();
    await input.press('Escape');
    const messages = page.locator('[data-testid="stChatMessage"]');

    // 4. Escape while a chosen file is still being selected cancels the choice.
    await input.fill('');
    await input.pressSequentially('fit @sca');
    await option('scan.csv').waitFor();
    await page.request.post(`${API}/test/hold/selection`);
    await input.press('Enter');
    await page.getByText('Selecting…', { exact: true }).waitFor();
    await input.press('Escape');
    assert.equal(await page.getByRole('listbox').count(), 0, 'Escape closed the list');
    await page.request.post(`${API}/test/release`);
    await page.waitForTimeout(2500);
    assert.equal(await input.inputValue(), 'fit @sca', 'the cancelled choice kept the draft');
    assert.equal(await label('scan.csv').count(), 0, 'the cancelled choice selected nothing');
    assert.equal(await messages.count(), 0, 'nothing was sent');

    // 5. Enter while files are still being listed keeps the draft; after
    // Escape, Enter sends the message as written.
    await input.fill('');
    await page.request.post(`${API}/test/hold/listing`);
    await input.pressSequentially('fit @sca');
    await page.getByText('Listing files…', { exact: true }).waitFor();
    await input.press('Enter');
    await page.waitForTimeout(1500);
    assert.equal(await input.inputValue(), 'fit @sca', 'Enter while listing kept the draft');
    assert.equal(await messages.count(), 0, 'Enter while listing sent nothing');
    await input.press('Escape');
    assert.equal(await page.getByText('Listing files…', { exact: true }).count(), 0, 'Escape closed the list');
    await page.request.post(`${API}/test/release`);
    await input.press('Enter');
    await messages.filter({ hasText: 'fit @sca' }).first().waitFor();
    console.log('picker browser test passed');
  } catch (error) {
    await page.screenshot({ path: '/tmp/juena-picker-browser-failure.png', fullPage: true });
    throw error;
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exit(1); });
