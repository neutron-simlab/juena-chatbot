// The list of files that opens while the user types `@` in the message box.

import { useEffect, useId, useState, type KeyboardEvent, type RefObject } from 'react';
import { flushSync } from 'react-dom';
import { ApiError, isSignedOut, listFiles, reasonFor, type Entry } from './api';
import { iconFor, nameOf } from './Files';
import { canBeNamed, insertMention, matching, mentionAt, type Typed } from './mention';

// The server lists one folder per request. These limits bound one look through a large workspace.
const MAX_DEPTH = 4, MAX_REQUESTS = 25, MAX_FILES = 500;

async function findFiles(thread: string, signal: AbortSignal) {
  const found: Entry[] = [];
  const folders = [{ path: '/workspace', offset: 0, depth: 0 }];
  for (let requests = 0; folders.length && requests < MAX_REQUESTS && found.length < MAX_FILES; requests++) {
    const { path, offset, depth } = folders.shift()!;
    const page = await listFiles(thread, path, offset, signal).catch(error => {
      // The workspace appears with its first file, and an answer may have removed a folder meanwhile.
      if (error instanceof ApiError && error.code === 'file_not_found') return null;
      throw error;
    });
    if (!page) continue;
    for (const entry of page.entries.filter(({ path }) => canBeNamed(path))) {
      if (!entry.is_dir) found.push(entry);
      else if (depth < MAX_DEPTH) folders.push({ path: entry.path, offset: 0, depth: depth + 1 });
    }
    if (page.next_offset !== null) folders.push({ path, offset: page.next_offset, depth });
  }
  return found;
}

const folderOf = (path: string) => path.slice('/workspace/'.length, path.lastIndexOf('/')) || 'workspace';

/**
 * Suggests files for the `@` before the cursor. The keyboard stays in the message
 * box, which tells screen readers the marked file.
 *
 * `enabled`: a file can be named now. `thread` is missing while JüNA does not know
 * the conversation, which has no files then.
 */
export function useMentions({ enabled, thread, field, text, onText, onExpired }: {
  enabled: boolean; thread?: string; field: RefObject<HTMLTextAreaElement | null>;
  text: string; onText: (text: string) => void; onExpired: () => void;
}) {
  const id = useId();
  const [typed, setTyped] = useState<Typed & { closed?: boolean } | null>(null);
  const [files, setFiles] = useState<Entry[] | null>(null); // null while looking
  const [problem, setProblem] = useState('');
  const [marked, setMarked] = useState(0);

  const open = enabled && !!typed && !typed.closed;
  const shown = open && files ? matching(files, typed.query) : [];
  const current = Math.min(marked, shown.length - 1);

  useEffect(() => {
    if (!open) return;
    setProblem('');
    setFiles(thread ? null : []);
    if (!thread) return;
    const look = new AbortController();
    findFiles(thread, look.signal).then(setFiles, error => {
      if (look.signal.aborted) return;
      if (isSignedOut(error)) return onExpired();
      setProblem(reasonFor(error));
      setFiles([]);
    });
    return () => look.abort();
  }, [open]);

  useEffect(() => { document.getElementById(`${id}-${current}`)?.scrollIntoView({ block: 'nearest' }); }, [current]);

  /** Looks at the text before the cursor again. A list closed with Escape stays closed for the same `@`. */
  const follow = ({ value, selectionStart }: HTMLTextAreaElement) => {
    const now = mentionAt(value, selectionStart);
    if (now?.query !== typed?.query) setMarked(0);
    setTyped(now && { ...now, closed: typed?.start === now.start && typed.closed });
  };
  const pick = ({ path }: Entry) => {
    const next = insertMention(text, typed!, path);
    setTyped(null);
    // The new text has to be in the box before the cursor can go behind the name.
    flushSync(() => onText(next.text));
    field.current!.setSelectionRange(next.cursor, next.cursor);
  };

  /** Takes the keys that belong to the list, and says whether it took this one. */
  const onKeyDown = (event: KeyboardEvent) => {
    // In Japanese, Chinese or Korean input these keys choose the word first.
    if (!open || event.nativeEvent.isComposing || event.keyCode === 229) return false;
    const move = event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0;
    const chosen = (event.key === 'Enter' || event.key === 'Tab') && !event.shiftKey;
    if (event.key === 'Escape') setTyped({ ...typed, closed: true });
    else if (move && shown.length) setMarked((current + move + shown.length) % shown.length);
    else if (chosen && shown.length) pick(shown[current]);
    // Nothing is sent while the files are still on their way.
    else if (!(chosen && event.key === 'Enter' && !files)) return false;
    event.preventDefault();
    return true;
  };

  const nothing = problem || (files?.length ? `No file matches “${typed?.query}”.` : 'No files in this conversation yet.');
  return {
    follow, onKeyDown, close: () => setTyped(null),
    field: enabled ? { 'aria-autocomplete': 'list' as const, ...(shown.length && { 'aria-controls': id, 'aria-activedescendant': `${id}-${current}` }) } : {},
    list: open && <div className="mentions">
      {shown.length > 0 && <ul role="listbox" id={id} aria-label="Files of this conversation">
        {shown.map((file, index) => <li key={file.path} id={`${id}-${index}`} role="option" aria-selected={index === current} title={file.path}
          onPointerMove={() => setMarked(index)} onMouseDown={event => event.preventDefault()} onClick={() => pick(file)}>
          {iconFor(file)}<span>{nameOf(file.path)}</span><small>{folderOf(file.path)}</small>
        </li>)}
      </ul>}
      {!files && <p>Looking for files…</p>}
      <p role="status">{files && !shown.length ? nothing : ''}</p>
    </div>,
  };
}
