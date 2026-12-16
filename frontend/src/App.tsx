import { useEffect, useRef, useState } from 'react';
import { Menu as MenuIcon, SquarePen } from 'lucide-react';
import { ApiError, deleteChat, getChats, getConfig, getUser, isSignedOut, reasonFor, renameChat, type Chat, type Config, type Settings, type User } from './api';
import { Chat as ChatView, prepareThread } from './Chat';
import { EMPTY, type Draft } from './Composer';
import { isLive } from './conversation';
import { Front, SignIn } from './SignIn';
import { nameOf, Sidebar, type Mark } from './Sidebar';
import { Drawer, useNarrow } from './ui';
import { useConversations } from './useConversations';

type Screen =
  | { name: 'loading' | 'unavailable' }
  | { name: 'sign-in'; config: Config; expired: boolean }
  | { name: 'home'; config: Config; user: User; chats: Chat[] };

/** Asks the API who is here, and decides from the answer what to show. */
async function firstScreen(): Promise<Screen> {
  try {
    const config = await getConfig();
    try {
      const [user, chats] = await Promise.all([getUser(), getChats()]);
      return { name: 'home', config, user, chats };
    } catch (error) {
      if (isSignedOut(error)) return { name: 'sign-in', config, expired: false };
      throw error;
    }
  } catch {
    return { name: 'unavailable' };
  }
}

export function App() {
  const [screen, setScreen] = useState<Screen>({ name: 'loading' });
  const load = () => void firstScreen().then(setScreen);
  useEffect(load, []);

  switch (screen.name) {
    case 'loading': return null;
    case 'unavailable': return <Front title="JüNA is not available right now">
      <p>Please try again in a few minutes.</p>
      <button type="button" className="button primary" onClick={load}>Try again</button>
    </Front>;
    case 'sign-in': return <SignIn {...screen} />;
    case 'home': return <Home {...screen}
      onChange={news => setScreen(now => now.name === 'home' ? { ...now, ...news } : now)}
      onExpired={() => setScreen({ name: 'sign-in', config: screen.config, expired: true })} />;
  }
}

/** The conversation named in the address, so a reload and the Back button find it again. */
const fromAddress = () => new URLSearchParams(location.search).get('thread');
const addressOf = (thread?: string) => thread ? `?thread=${encodeURIComponent(thread)}` : location.pathname;

function Home({ config, user, chats, onChange, onExpired }: {
  config: Config; user: User; chats: Chat[]; onChange: (news: { chats?: Chat[]; user?: User }) => void; onExpired: () => void;
}) {
  const narrow = useNarrow();
  const [menuOpen, setMenuOpen] = useState(false);
  const [problem, setProblem] = useState('');
  const [settings, setSettings] = useState<Settings>({ model: config.default_model, level: config.default_level });
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [unread, setUnread] = useState<string[]>([]);
  // The page names a new conversation itself. The API learns about it with the first question.
  const [fresh, setFresh] = useState<string>(() => crypto.randomUUID());
  const [current, setCurrent] = useState(() => fromAddress() ?? fresh);
  const shown = useRef(current);
  shown.current = current;

  const listChats = async () => onChange({ chats: await getChats() });
  const conversations = useConversations({
    settings, onExpired,
    onStarted: thread => {
      if (thread === shown.current) history.replaceState(null, '', addressOf(thread));
      void listChats().catch(() => {}); // the answer is more important than the list
    },
    onEnded: thread => { if (thread !== shown.current) setUnread(now => [...now, thread]); },
  });

  const change = async (request: Promise<unknown>) => {
    let refusal = '';
    try {
      await request.catch(error => {
        if (!(error instanceof ApiError)) throw error;
        refusal = error.message;
      });
      // Also after a refusal: another tab may have changed the list meanwhile.
      await listChats();
      setProblem(refusal);
      return !refusal;
    } catch (error) {
      if (isSignedOut(error)) onExpired();
      else setProblem(reasonFor(error));
      return false;
    }
  };

  const show = (thread: string) => {
    setCurrent(thread);
    setUnread(now => now.filter(item => item !== thread));
    setMenuOpen(false);
  };
  const open = (thread: string) => {
    if (thread !== current) history.pushState(null, '', addressOf(thread));
    show(thread);
  };
  const startNew = () => {
    const thread = conversations.all[fresh]?.length ? crypto.randomUUID() : fresh;
    setFresh(thread);
    if (fromAddress()) history.pushState(null, '', addressOf());
    show(thread);
  };
  useEffect(() => {
    const go = () => show(fromAddress() ?? fresh);
    addEventListener('popstate', go);
    return () => removeEventListener('popstate', go);
  }, [fresh]);

  useEffect(() => {
    if (current === fresh) return;
    void conversations.open(current).catch(error => {
      if (isSignedOut(error)) return onExpired();
      setProblem(reasonFor(error));
      if (error instanceof ApiError && shown.current === current) startNew(); // deleted, or never existed
    });
  }, [current]);

  useEffect(prepareThread, []);

  // Blablador is connected in another tab. Coming back is the moment to look again.
  useEffect(() => {
    if (user.chat_ready) return;
    const look = () => { if (!document.hidden) getUser().then(user => onChange({ user }), () => {}); };
    document.addEventListener('visibilitychange', look);
    return () => document.removeEventListener('visibilitychange', look);
  }, [user.chat_ready]);

  const markOf = (thread: string): Mark | undefined => {
    const last = conversations.all[thread]?.at(-1);
    if (isLive(last)) return 'running';
    if (thread === current) return undefined;
    if (last?.ask) return 'asks';
    return !unread.includes(thread) ? undefined : last?.state === 'failed' ? 'failed' : 'unread';
  };
  const turns = conversations.all[current];
  const chat = chats.find(chat => chat.thread_id === current);
  const sidebar = (onClose?: () => void) => <Sidebar {...{ chats, current, problem, onClose, markOf }}
    name={user.display_name || user.email || 'Account'} onOpen={open} onNew={startNew}
    onRename={(id, title) => change(renameChat(id, title))}
    onDelete={async id => { if (await change(deleteChat(id)) && id === shown.current) startNew(); }} />;

  return <div className="app">
    {!narrow && <aside aria-label="Menu">{sidebar()}</aside>}
    <main>
      {(narrow || chat) && <header className="bar">
        {narrow && <button type="button" className="icon-button" aria-label="Open menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(true)}><MenuIcon aria-hidden /></button>}
        {chat && <h1>{nameOf(chat)}</h1>}<span className="spacer" />
        {narrow && <button type="button" className="icon-button" aria-label="New chat" onClick={startNew}><SquarePen aria-hidden /></button>}
      </header>}
      {turns || current === fresh
        ? <ChatView key={current} thread={current} turns={turns ?? []} draft={drafts[current] ?? EMPTY}
            {...{ conversations, config, user, settings, onExpired }} onSettings={setSettings}
            onDraft={change => setDrafts(now => ({ ...now, [current]: change(now[current] ?? EMPTY) }))} />
        : <p className="opening note" role="status">Opening the conversation…</p>}
    </main>
    {narrow && menuOpen && <Drawer side="left" label="Menu" onClose={() => setMenuOpen(false)}>{sidebar}</Drawer>}
  </div>;
}
