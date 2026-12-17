import { useRef, useState, type ReactNode } from 'react';
import { ChevronRight, LoaderCircle, LogOut, MessageCircleQuestion, PanelLeftClose, Pencil, Plus, Settings, Trash2, TriangleAlert, UserRound, X } from 'lucide-react';
import type { Chat } from './api';
import { remember, remembered } from './remember';
import { Confirm, Menu } from './ui';

const isToday = (time: string) => new Date(time).toDateString() === new Date().toDateString();

export const hasName = (chat: Chat) => chat.title !== 'New Chat';
/** A conversation without a name is listed under the start of its id, as in Streamlit. */
export const nameOf = (chat: Chat) => hasName(chat) ? chat.title : `Chat ${chat.thread_id.slice(0, 8)}`;

/** What happens in a conversation the user is not looking at. */
export type Mark = 'running' | 'asks' | 'failed' | 'unread';
const MARKS: Record<Mark, { text: string; icon: ReactNode }> = {
  running: { text: 'JüNA is working', icon: <LoaderCircle className="spin" aria-hidden /> },
  asks: { text: 'JüNA needs your answer', icon: <MessageCircleQuestion aria-hidden /> },
  failed: { text: 'The answer failed', icon: <TriangleAlert aria-hidden /> },
  unread: { text: 'New answer', icon: <span className="dot" /> },
};
/** A folded group shows one mark for all its conversations. */
const URGENT_FIRST: Mark[] = ['asks', 'failed', 'unread', 'running'];

export function Sidebar({ chats, current, name, problem, markOf, onOpen, onNew, onRename, onDelete, onProfile, onAdmin, onClose, onHide }: {
  chats: Chat[]; current: string; name: string; problem: string; markOf: (id: string) => Mark | undefined;
  onOpen: (id: string) => void; onNew: () => void; onRename: (id: string, title: string) => void; onDelete: (id: string) => void;
  onProfile: () => void;
  /** Given only to administrators. */
  onAdmin?: () => void;
  /** Given in a drawer, which is closed. Beside the conversation the menu is hidden instead. */
  onClose?: () => void; onHide: () => void;
}) {
  const [renaming, setRenaming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<Chat | null>(null);
  const signOut = useRef<HTMLFormElement>(null);
  const today = chats.filter(chat => isToday(chat.updated_at)), earlier = chats.filter(chat => !isToday(chat.updated_at));
  const groups = [{ when: 'Today', list: today }, { when: 'Earlier', list: earlier }].filter(group => group.list.length > 0);
  // The list is never all folded at first, and the open conversation can be seen in it.
  const [unfolded, setUnfolded] = useState<Record<string, boolean>>(() => ({
    Today: remembered('chats-Today') !== 'folded',
    Earlier: (remembered('chats-Earlier') ?? (today.length ? 'folded' : 'open')) === 'open' || earlier.some(chat => chat.thread_id === current),
  }));
  const fold = (when: string, open: boolean) => {
    if (open === unfolded[when]) return; // the browser also reports the state a group starts with
    setUnfolded(now => ({ ...now, [when]: open }));
    remember(`chats-${when}`, open ? 'open' : 'folded');
  };
  const waiting = chats.filter(chat => ![undefined, 'running'].includes(markOf(chat.thread_id)));

  return <div className="sidebar">
    <div className="brand">
      <img src={`${import.meta.env.BASE_URL}logo.png`} alt="" width="32" height="32" /><strong>JüNA</strong><span className="spacer" />
      {onClose
        ? <button type="button" className="icon-button" aria-label="Close menu" onClick={onClose}><X aria-hidden /></button>
        : <button type="button" className="icon-button" aria-label="Hide menu" onClick={onHide}><PanelLeftClose aria-hidden /></button>}
    </div>
    <button type="button" className="button new" onClick={onNew}><Plus aria-hidden />New chat</button>
    {problem && <p className="problem" role="alert"><TriangleAlert aria-hidden />{problem}</p>}
    <nav aria-label="Conversations">
      {groups.length === 0 && <p className="note">No conversations yet.</p>}
      {groups.map(({ when, list }) => <details key={when} open={unfolded[when]} onToggle={event => fold(when, event.currentTarget.open)}>
        <summary><ChevronRight className="chevron" aria-hidden />{when} ({list.length})
          {!unfolded[when] && <MarkSign mark={URGENT_FIRST.find(mark => list.some(chat => markOf(chat.thread_id) === mark))} />}</summary>
        <ul>{list.map(chat => <li key={chat.thread_id}>
          {renaming === chat.thread_id
            ? <form onSubmit={event => {
                event.preventDefault();
                const title = String(new FormData(event.currentTarget).get('title')).trim();
                if (title && title !== chat.title) onRename(chat.thread_id, title);
                setRenaming(null);
              }}>
                <input name="title" aria-label="Conversation name" defaultValue={nameOf(chat)} maxLength={500} autoFocus onFocus={event => event.target.select()}
                  onBlur={() => setRenaming(null)} onKeyDown={event => { if (event.key === 'Escape') setRenaming(null); }} />
              </form>
            : <>
                <button type="button" className="chat" title={nameOf(chat)} aria-current={chat.thread_id === current ? 'page' : undefined} onClick={() => onOpen(chat.thread_id)}><span>{nameOf(chat)}</span><MarkSign mark={markOf(chat.thread_id)} /></button>
                <Menu label={`Options for ${nameOf(chat)}`} items={[
                  { label: 'Rename', icon: <Pencil aria-hidden />, onSelect: () => setRenaming(chat.thread_id) },
                  { label: 'Delete', icon: <Trash2 aria-hidden />, danger: true, onSelect: () => setDeleting(chat) },
                ]} />
              </>}
        </li>)}</ul>
      </details>)}
    </nav>
    <p className="hidden" role="status">{waiting.map(chat => `${MARKS[markOf(chat.thread_id)!].text}: ${nameOf(chat)}.`).join(' ')}</p>
    {/* A real form, because signing out leads the browser through IFFLogin's pages. */}
    <form ref={signOut} action="/auth/logout" method="post" hidden />
    <Menu label="Account" className="account" align="start" items={[
      { label: 'My profile', icon: <UserRound aria-hidden />, onSelect: onProfile },
      ...(onAdmin ? [{ label: 'Administration', icon: <Settings aria-hidden />, onSelect: onAdmin }] : []),
      { label: 'Sign out', icon: <LogOut aria-hidden />, onSelect: () => signOut.current!.submit() },
    ]}><span className="avatar" aria-hidden>{[...name][0]}</span><span className="account-name">{name}</span></Menu>
    {deleting && <Confirm title="Delete this conversation?" action="Delete conversation" onClose={() => setDeleting(null)}
      text={`“${nameOf(deleting)}” and its files are removed for good.`}
      onConfirm={() => { onDelete(deleting.thread_id); setDeleting(null); }} />}
  </div>;
}

function MarkSign({ mark }: { mark?: Mark }) {
  return mark && <span className="mark" title={MARKS[mark].text}>{MARKS[mark].icon}<span className="hidden">{MARKS[mark].text}</span></span>;
}
