// The files of one conversation, under the same folders and paths JüNA uses.

import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { ArrowLeft, Download, FileCode, FileText, Folder, Image, MessageSquareQuote, Pencil, RefreshCw, X } from 'lucide-react';
import { ApiError, fileAddress, isSignedOut, listFiles, openFile, reasonFor, saveFile, type Entry, type FileView } from './api';
import { Confirm } from './ui';

// Markdown files are drawn like answers, and the editor is larger still. Both come only when needed.
const RichText = lazy(() => import('./RichText').then(({ RichText }) => ({ default: RichText })));
const Editor = lazy(() => import('./Editor'));

/** A file being edited: its text now, and the file as it was when editing began. */
type Edit = { text: string; original: string; revision: string };
// Kept outside the panel, so an edit survives leaving the file, closing the panel or switching chats.
const edits = new Map<string, Edit>();
const keyOf = (thread: string, path: string) => `${thread} ${path}`;
const unsaved = (edit?: Edit | null) => !!edit && edit.text !== edit.original;
function keep(thread: string, path: string, edit: Edit | null) {
  if (edit) edits.set(keyOf(thread, path), edit); else edits.delete(keyOf(thread, path));
}
// Only closing or reloading the page loses them, and the browser asks first.
addEventListener('beforeunload', event => { if ([...edits.values()].some(unsaved)) event.preventDefault(); });
/** The most the server saves, as it counts: in bytes. */
const MAX_EDIT = 1024 * 1024;

export const nameOf = (path: string) => path.slice(path.lastIndexOf('/') + 1);
const PICTURE = /\.(png|jpe?g|gif|webp|svg)$/i;
const CODE = /\.(py|ipynb|json|ya?ml|sh|js|ts|c|h|f90|toml|ini|cfg)$/i;
const sizeOf = (bytes: number) => bytes < 1000 ? `${bytes} B` : bytes < 1e6 ? `${(bytes / 1e3).toFixed(1)} kB` : `${(bytes / 1e6).toFixed(1)} MB`;
export const iconFor = ({ path, is_dir }: Entry) => is_dir ? <Folder aria-hidden /> : PICTURE.test(path) ? <Image aria-hidden />
  : CODE.test(path) ? <FileCode aria-hidden /> : <FileText aria-hidden />;

/**
 * `exists`: JüNA knows the conversation; a new one has no files until its first question.
 * `live`: an answer is running. When it ends, the panel looks again, because answers write files.
 */
export function Files({ thread, exists, live, onAsk, onClose, onExpired }: {
  thread: string; exists: boolean; live: boolean;
  onAsk: (path: string) => void; onClose: () => void; onExpired: () => void;
}) {
  const [folder, setFolder] = useState('/');
  const [entries, setEntries] = useState<Entry[] | null>(null);
  const [next, setNext] = useState<number | null>(null);
  const [path, setPath] = useState<string | null>(null);
  const [file, setFile] = useState<FileView | null>(null);
  const [problem, setProblem] = useState('');
  const [looks, setLooks] = useState(0); // counts Refresh
  const panel = useRef<HTMLDivElement>(null);
  const moved = useRef(false);

  const fail = (error: unknown) => {
    if (isSignedOut(error)) onExpired();
    else setProblem(reasonFor(error));
  };

  useEffect(() => {
    if (!exists) return;
    let alive = true;
    setEntries(null);
    listFiles(thread, folder).then(page => {
      if (!alive) return;
      setEntries(page.entries);
      setNext(page.next_offset);
      setProblem('');
    }, error => {
      if (!alive) return;
      // A workspace folder appears with the first file written into it.
      if (error instanceof ApiError && error.code === 'file_not_found') return setEntries([]);
      fail(error);
    });
    return () => { alive = false; };
  }, [thread, exists, folder, looks, live]);

  useEffect(() => {
    if (!path) return setFile(null);
    let alive = true;
    openFile(thread, path).then(found => { if (alive) setFile(found); }, error => {
      if (!alive) return;
      fail(error);
      if (error instanceof ApiError && error.code === 'file_not_found') setPath(null);
    });
    return () => { alive = false; };
  }, [thread, path, looks, live]);

  // The button that was pressed is gone afterwards. The focus goes to what replaced it.
  useEffect(() => {
    if (!moved.current) return;
    moved.current = false;
    panel.current!.querySelector<HTMLElement>(path ? 'h2' : '.crumbs [aria-current]')?.focus();
  }, [folder, path]);
  const go = (change: () => void) => { moved.current = true; setProblem(''); change(); };
  // The old folder's list goes at once, so it never shows under the new folder's name.
  const openFolder = (target: string) => go(() => { setEntries(null); setNext(null); setFolder(target); });

  const more = async () => {
    try {
      const page = await listFiles(thread, folder, next!);
      setEntries(now => [...now ?? [], ...page.entries]);
      setNext(page.next_offset);
    } catch (error) {
      fail(error);
    }
  };

  const parts = folder.split('/').filter(Boolean);
  // The aside or the drawer around it is the landmark named "Files".
  return <div ref={panel} className="files" id="files">
    <header className="files-bar">
      {path && <button type="button" className="icon-button" aria-label="Back to the folder" onClick={() => go(() => setPath(null))}><ArrowLeft aria-hidden /></button>}
      <h2 tabIndex={-1}>{path ? nameOf(path) : 'Files'}</h2>
      {exists && <button type="button" className="icon-button" aria-label="Look again" title="Look again" onClick={() => setLooks(now => now + 1)}><RefreshCw aria-hidden /></button>}
      <button type="button" className="icon-button" aria-label="Close files" onClick={onClose}><X aria-hidden /></button>
    </header>
    <div className="files-body">
      {problem && <p className="problem" role="alert">{problem}</p>}
      {!exists ? <p className="note">No files yet. Attach one to your message, or ask JüNA to make a plot or a script.</p>
        : path ? <OpenFile key={path} {...{ thread, path, file, live, onAsk, onExpired }} onSaved={setFile} onLookAgain={() => setLooks(now => now + 1)} />
        : <>
          <nav className="crumbs" aria-label="Folder"><ol>
            {['', ...parts].map((part, index) => {
              const target = '/' + parts.slice(0, index).join('/');
              return <li key={target}><button type="button" aria-current={target === folder ? 'location' : undefined}
                onClick={() => target !== folder && openFolder(target)}>{part || 'All files'}</button></li>;
            })}
          </ol></nav>
          {folder.startsWith('/findings') && <p className="note">What specialists noted along the way. These are not checked results of running code.</p>}
          {!entries ? <p className="note" role="status">Loading…</p>
            : !entries.length ? <p className="note">{folder === '/workspace/.scratch'
                ? 'This folder is empty. JüNA deletes its helper scripts after each answer. The files it keeps for you are in workspace/outputs.'
                : 'This folder is empty.'}</p>
            : <ul className="entries">{entries.map(entry => <li key={entry.path}>
                <button type="button" onClick={() => entry.is_dir ? openFolder(entry.path) : go(() => setPath(entry.path))}>
                  {iconFor(entry)}<span>{nameOf(entry.path)}</span>
                  {unsaved(edits.get(keyOf(thread, entry.path))) && <small className="unsaved">not saved</small>}
                  {!entry.is_dir && <small>{sizeOf(entry.size)}</small>}
                </button></li>)}</ul>}
          {next !== null && <button type="button" className="button small" onClick={() => void more()}>Show more</button>}
        </>}
    </div>
  </div>;
}

function OpenFile({ thread, path, file, live, onAsk, onSaved, onLookAgain, onExpired }: {
  thread: string; path: string; file: FileView | null; live: boolean;
  onAsk: (path: string) => void; onSaved: (file: FileView) => void; onLookAgain: () => void; onExpired: () => void;
}) {
  const [edit, setEdit] = useState(() => edits.get(keyOf(thread, path)) ?? null);
  const [saving, setSaving] = useState(false);
  const [news, setNews] = useState('');
  const [problem, setProblem] = useState('');
  const [conflict, setConflict] = useState(false);
  const [discarding, setDiscarding] = useState(false);
  const change = (next: Edit | null) => { keep(thread, path, next); setEdit(next); };
  const changed = unsaved(edit);
  const address = fileAddress(thread, path);

  const save = async () => {
    const { text, revision } = edit!;
    const bytes = new TextEncoder().encode(text).length;
    if (bytes > MAX_EDIT) return setProblem(`The text has ${sizeOf(bytes)}. JüNA saves at most ${sizeOf(MAX_EDIT)}.`);
    setSaving(true);
    setNews('');
    setProblem('');
    try {
      // The version the edit started from, not the newest one: if the file changed meanwhile, JüNA refuses.
      const saved = await saveFile(thread, path, text, revision);
      onSaved({ ...file!, text, size: bytes, revision: saved.revision });
      change(null);
      setNews('Saved. JüNA reads this version from now on.');
    } catch (error) {
      if (isSignedOut(error)) onExpired();
      else if (error instanceof ApiError && error.code === 'revision_conflict') setConflict(true);
      else setProblem(reasonFor(error));
    } finally {
      setSaving(false);
    }
  };
  const stop = () => { change(null); setConflict(false); setProblem(''); };

  return <>
    <p className="file-facts"><code>{path}</code>
      {file && <span>{sizeOf(file.size)}{!file.writable && ' · read-only'}</span>}</p>
    <p className="notice" role="status">{news}</p>
    {problem && <p className="problem" role="alert">{problem}</p>}
    {conflict && <div className="problem" role="alert">
      <p>This file changed after you started editing it, so your version was not saved. Copy your changes if you need them, then load the new version.</p>
      <button type="button" className="button small" onClick={() => { stop(); onLookAgain(); }}>Load the new version</button>
    </div>}
    {edit ? <>
      <Suspense fallback={<p className="note" role="status">Opening the editor…</p>}>
        <Editor path={path} text={edit.text} label={`Text of ${nameOf(path)}`} onChange={text => change({ ...edit, text })} />
      </Suspense>
      {live && <p className="note" id="save-later">You can save once JüNA has finished answering.</p>}
      <div className="row">
        {/* Not `disabled`: the button stays in the keyboard's path, where the note above explains it. */}
        <button type="button" className="button primary" aria-disabled={!changed || saving || live}
          aria-describedby={live ? 'save-later' : undefined} onClick={() => changed && !saving && !live && void save()}>{saving ? 'Saving…' : 'Save'}</button>
        <button type="button" className="button" disabled={saving} onClick={() => changed ? setDiscarding(true) : stop()}>Cancel</button>
        {changed && <span className="note">Not saved yet</span>}
      </div>
    </> : <>
      {!file ? <p className="note" role="status">Opening the file…</p>
        // The address changes with the file's content, so a changed picture is fetched again.
        : PICTURE.test(path) ? <img className="file-picture" src={`${address}&version=${file.revision ?? file.modified_at}`} alt={nameOf(path)} />
        : !file.is_text ? <p className="note">This file cannot be shown here. Download it to open it.</p>
        : /\.md$/i.test(path) ? <Suspense fallback={<p className="note">Opening the file…</p>}><div className="answer"><RichText text={file.text} /></div></Suspense>
        : <pre className="file-text" tabIndex={0} aria-label={`Text of ${nameOf(path)}`}>{file.text}</pre>}
      {file?.truncated && <p className="note">The file is large, so only its start is shown.</p>}
      <div className="row">
        <button type="button" className="button primary" onClick={() => onAsk(path)}><MessageSquareQuote aria-hidden />Ask about this file</button>
        {file?.editable && file.revision && <button type="button" className="button" onClick={() => { setNews(''); change({ text: file.text, original: file.text, revision: file.revision! }); }}>
          <Pencil aria-hidden />Edit</button>}
        <a className="button" href={address} download={nameOf(path)}><Download aria-hidden />Download</a>
      </div>
    </>}
    {discarding && <Confirm title="Discard your changes?" action="Discard changes" onClose={() => setDiscarding(false)}
      text={`Your changes to ${nameOf(path)} are lost.`} onConfirm={() => { setDiscarding(false); stop(); }} />}
  </>;
}
