// How a message names a file of its conversation. The server reads the same
// form (juena_core.sandbox.selection.mention_for) and gives that file to the analysis.

const UPLOADS = '/workspace/uploads';

/**
 * `@name` for a file directly in the uploads folder, otherwise `@/workspace/...`,
 * in quotes when it contains a space. Null for a file no name can reach.
 */
export function mentionFor(path: string): string | null {
  if (!path.startsWith('/workspace/') || path.includes('"') || /[\u0000-\u001f]/.test(path)) return null;
  const slash = path.lastIndexOf('/');
  const token = path.slice(0, slash) === UPLOADS ? path.slice(slash + 1) : path;
  return /\s/.test(token) ? `@"${token}"` : `@${token}`;
}

/** What "Ask about this file" adds to the message: the @ name when analysis can use it, else the path. */
export function askAbout(draft: string, path: string, analysis: boolean) {
  const name = analysis && canBeNamed(path) ? mentionFor(path) : `\`${path}\``;
  return draft.trim() ? `${draft.trimEnd()} ${name} ` : `Please look at ${name}: `;
}

/** The `@` being typed: where it stands, and what follows it up to the cursor. */
export type Typed = { start: number; query: string };

/** Only an `@` at the start or after a space counts, so an e-mail address opens no list. */
export function mentionAt(text: string, cursor: number): Typed | null {
  const typed = /(?:^|\s)@([^\s@]{0,40})$/.exec(text.slice(0, cursor));
  return typed && { start: cursor - typed[1].length - 1, query: typed[1] };
}

const WORKSPACE = '/workspace/';
/** What analysis accepts: no hidden files, and not JüNA's own history of the conversation. */
export const canBeNamed = (path: string) => mentionFor(path) !== null
  && !path.startsWith(`${WORKSPACE}conversation_history/`) && !path.split('/').some(name => name.startsWith('.'));

/** The newest files whose name or folder contains what was typed. */
export function matching<File extends { path: string; modified_at: string | null }>(files: File[], query: string) {
  return files.filter(({ path }) => path.slice(WORKSPACE.length).toLowerCase().includes(query.toLowerCase()))
    .sort((a, b) => (b.modified_at ?? '').localeCompare(a.modified_at ?? '')).slice(0, 8);
}

/** Puts the name of a file in place of what was typed, with the cursor behind it. */
export function insertMention(text: string, { start, query }: Typed, path: string) {
  const before = `${text.slice(0, start)}${mentionFor(path)} `;
  const after = text.slice(start + 1 + query.length).replace(/^\s/, '');
  return { text: before + after, cursor: before.length };
}
