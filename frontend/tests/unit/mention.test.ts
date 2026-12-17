import { describe, expect, test } from 'vitest';
import { askAbout, canBeNamed, insertMention, matching, mentionAt, mentionFor } from '../../src/mention';

// What juena_core.sandbox.selection.mention_for returns for the same paths.
const SERVER: [string, string | null][] = [
  ['/workspace/uploads/scan.csv', '@scan.csv'],
  ['/workspace/uploads/scan data.csv', '@"scan data.csv"'],
  ['/workspace/outputs/fit.png', '@/workspace/outputs/fit.png'],
  ['/workspace/uploads/sub/a.txt', '@/workspace/uploads/sub/a.txt'],
  ['/workspace/my folder/a.txt', '@"/workspace/my folder/a.txt"'],
  ['/inputs/a.txt', null],
  ['/findings/report.md', null],
  ['/workspace/uploads/say "hi".txt', null],
  ['/workspace/uploads/tab\tname.txt', null],
];

describe('a file is named in a message as the server reads it', () => {
  test.each(SERVER)('%s', (path, name) => expect(mentionFor(path)).toBe(name));
});

describe('Ask about this file', () => {
  test('starts a message', () => expect(askAbout('', '/workspace/uploads/scan.csv', true)).toBe('Please look at @scan.csv: '));
  test('joins what is already typed', () => expect(askAbout('Compare  ', '/workspace/uploads/scan.csv', true)).toBe('Compare @scan.csv '));
  test('names the path when no analysis can take the file', () =>
    expect(askAbout('', '/workspace/uploads/scan.csv', false)).toBe('Please look at `/workspace/uploads/scan.csv`: '));
  test('names the path of a hidden file, which analysis does not accept', () =>
    expect(askAbout('', '/workspace/.scratch/fit.py', true)).toBe('Please look at `/workspace/.scratch/fit.py`: '));
  test('names the path of a file outside the workspace', () =>
    expect(askAbout('', '/findings/report.md', true)).toBe('Please look at `/findings/report.md`: '));
});

describe('typing @ in the message box', () => {
  test.each<[string, string, object | null]>([
    ['at the start', '@', { start: 0, query: '' }],
    ['after a space', 'fit @sc', { start: 4, query: 'sc' }],
    ['after a line break', 'fit\n@sc', { start: 4, query: 'sc' }],
    ['not inside an e-mail address', 'ask someone@example.org', null],
    ['not once the name is finished', '@scan.csv ', null],
  ])('%s', (_, text, typed) => expect(mentionAt(text, text.length)).toEqual(typed));

  test('only what is before the cursor counts', () => expect(mentionAt('@scan and more', 3)).toEqual({ start: 0, query: 'sc' }));

  test('the name replaces what was typed, with one space behind it', () => {
    expect(insertMention('fit @sc please', { start: 4, query: 'sc' }, '/workspace/uploads/scan.csv')).toEqual({ text: 'fit @scan.csv please', cursor: 14 });
    expect(insertMention('@my', { start: 0, query: 'my' }, '/workspace/uploads/my data.csv')).toEqual({ text: '@"my data.csv" ', cursor: 15 });
  });
});

describe('the files offered for @', () => {
  const file = (path: string, modified_at: string | null) => ({ path, modified_at });
  const files = [file('/workspace/uploads/old.csv', '2026-01-01T00:00:00Z'), file('/workspace/outputs/fit.png', null), file('/workspace/uploads/New.csv', '2026-02-01T00:00:00Z')];
  const names = (query: string) => matching(files, query).map(({ path }) => path.slice('/workspace/'.length));
  test('are the newest first', () => expect(names('')).toEqual(['uploads/New.csv', 'uploads/old.csv', 'outputs/fit.png']));
  test('match by name or folder, in any case', () => {
    expect(names('new')).toEqual(['uploads/New.csv']);
    expect(names('outputs')).toEqual(['outputs/fit.png']);
  });
  test('never include hidden files, JüNA’s history or files outside the workspace', () =>
    expect(['/workspace/uploads/.env', '/workspace/.scratch/a.txt', '/workspace/conversation_history/1.md', '/findings/a.md', '/workspace/a.txt'].filter(canBeNamed)).toEqual(['/workspace/a.txt']));
});
