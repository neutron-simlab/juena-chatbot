import { useEffect, useRef, useState } from 'react';
import { FolderOpen, Menu as MenuIcon, PanelLeftOpen, SquarePen } from 'lucide-react';
import { Admin } from './Admin';
import { ApiError, deleteChat, getChats, getConfig, getUser, isSignedOut, nameChat, reasonFor, renameChat, type Chat, type Config, type Keys, type Settings, type User } from './api';
import { useApproval } from './Blablador';
import { Chat as ChatView, prepareThread } from './Chat';
import { EMPTY, type Draft } from './Composer';
import { isLive } from './conversation';
import { Files } from './Files';
import { askAbout } from './mention';
import { Profile } from './Profile';
import { remember, remembered } from './remember';
import { Front, SignIn } from './SignIn';
import { hasName, nameOf, Sidebar, type Mark } from './Sidebar';
import { Drawer, useNarrow, useWide } from './ui';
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
type Page = 'chat' | 'profile' | 'admin';
const pageInAddress = (): Page => {
  const page = new URLSearchParams(location.search).get('page');
  return page === 'profile' || page === 'admin' ? page : 'chat';
};

function Home({ config, user, chats, onChange, onExpired }: {
  config: Config; user: User; chats: Chat[]; onChange: (news: { chats?: Chat[]; user?: User }) => void; onExpired: () => void;
}) {
  const narrow = useNarrow(), wide = useWide();
  const [menuOpen, setMenuOpen] = useState(false);
  // On a wide screen the menu stays beside the conversation until the user hides it.
  const [menuHidden, setMenuHidden] = useState(() => remembered('menu-hidden') === 'yes');
  const hideMenu = (hide: boolean) => {
    setMenuHidden(hide);
    remember('menu-hidden', hide ? 'yes' : 'no');
    // The button that was pressed is gone. The focus goes to the one that reverses it.
    requestAnimationFrame(() => document.querySelector<HTMLElement>(`[aria-label="${hide ? 'Show' : 'Hide'} menu"]`)?.focus());
  };
  // Open from the start where there is room for it, as a drawer elsewhere.
  const [filesOpen, setFilesOpen] = useState(wide);
  useEffect(() => setFilesOpen(wide), [wide]);
  const [chosenPage, setPage] = useState<Page>(pageInAddress);
  // The API refuses everybody else too. This only saves them an empty page.
  const page = chosenPage === 'admin' && !user.is_admin ? 'chat' : chosenPage;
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
  /** The keys a change answered with, or asks for them. */
  const updateKeys = (keys?: Keys) => {
    if (keys) onChange({ user: { ...user, credentials: keys, chat_ready: keys.blablador.available } });
    else getUser().then(user => onChange({ user }), () => {});
  };
  const approval = useApproval({ onConnected: () => updateKeys(), onExpired });
  const conversations = useConversations({
    settings, onExpired,
    onStarted: thread => {
      // Not while another page is open: its address stays until the user goes back.
      if (thread === shown.current && pageInAddress() === 'chat') history.replaceState(null, '', addressOf(thread));
      void listChats().catch(() => {}); // the answer is more important than the list
    },
    onEnded: thread => {
      if (thread !== shown.current) setUnread(now => [...now, thread]);
      if (chats.some(chat => chat.thread_id === thread && hasName(chat))) return;
      // Without a name the list still works, so a failure here is not worth a message.
      nameChat(thread).then(({ named }) => named ? listChats() : undefined).catch(() => {});
    },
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
    setPage('chat');
    setCurrent(thread);
    setUnread(now => now.filter(item => item !== thread));
    setMenuOpen(false);
  };
  const open = (thread: string) => {
    if (thread !== current || page !== 'chat') history.pushState(null, '', addressOf(thread));
    show(thread);
  };
  const startNew = () => {
    const thread = conversations.all[fresh]?.length ? crypto.randomUUID() : fresh;
    setFresh(thread);
    if (fromAddress() || page !== 'chat') history.pushState(null, '', addressOf());
    show(thread);
  };
  const openPage = (name: Page) => {
    if (page !== name) history.pushState(null, '', `?page=${name}`);
    setPage(name);
    setMenuOpen(false);
  };
  const openProfile = () => openPage('profile');
  /** Back to the conversation that was open before. A new one gets an address with its first question. */
  const backToChat = () => {
    history.pushState(null, '', current !== fresh || conversations.all[fresh]?.length ? addressOf(current) : addressOf());
    show(current);
  };
  useEffect(() => {
    const go = () => {
      const page = pageInAddress();
      if (page === 'chat') show(fromAddress() ?? fresh); else setPage(page);
    };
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
  const chat = page === 'chat' ? chats.find(chat => chat.thread_id === current) : undefined;
  const files = (onClose: () => void) => <Files key={current} thread={current} exists={!!chat} live={isLive(turns?.at(-1))} {...{ onClose, onExpired }}
    onAsk={path => {
      setDrafts(now => ({ ...now, [current]: { ...now[current] ?? EMPTY, text: askAbout(now[current]?.text ?? '', path, config.analysis) } }));
      if (!wide) onClose();
      requestAnimationFrame(() => document.querySelector<HTMLTextAreaElement>('.composer textarea')?.focus());
    }} />;
  const sidebar = (onClose?: () => void) => <Sidebar {...{ chats, problem, onClose, markOf }} current={page === 'chat' ? current : ''} onHide={() => hideMenu(true)}
    name={user.display_name || user.email || 'Account'} onOpen={open} onNew={startNew} onProfile={openProfile} onAdmin={user.is_admin ? () => openPage('admin') : undefined}
    onRename={(id, title) => change(renameChat(id, title))}
    onDelete={async id => { if (await change(deleteChat(id)) && id === shown.current) startNew(); }} />;

  return <div className="app">
    {!narrow && !menuHidden && <aside aria-label="Menu">{sidebar()}</aside>}
    <main>
      {(narrow || menuHidden || chat) && <header className="bar">
        {narrow && <button type="button" className="icon-button" aria-label="Open menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(true)}><MenuIcon aria-hidden /></button>}
        {!narrow && menuHidden && <button type="button" className="icon-button" aria-label="Show menu" onClick={() => hideMenu(false)}><PanelLeftOpen aria-hidden /></button>}
        {chat && <h1>{nameOf(chat)}</h1>}<span className="spacer" />
        {chat && <button type="button" className="button small" aria-expanded={filesOpen} aria-controls={filesOpen ? 'files' : undefined}
          onClick={() => setFilesOpen(!filesOpen)}><FolderOpen aria-hidden />Files</button>}
        {(narrow || menuHidden) && <button type="button" className="icon-button" aria-label="New chat" onClick={startNew}><SquarePen aria-hidden /></button>}
      </header>}
      {page === 'profile'
        ? <Profile {...{ user, approval, onExpired }} onKeys={updateKeys} onBack={backToChat}
            onEvaluation={evaluation => onChange({ user: { ...user, evaluation } })} />
        : page === 'admin'
        ? <Admin onExpired={onExpired} onBack={backToChat} />
        : turns || current === fresh
        ? <ChatView key={current} thread={current} turns={turns ?? []} draft={drafts[current] ?? EMPTY}
            {...{ conversations, config, user, settings, approval, onExpired }} onSettings={setSettings} onProfile={openProfile}
            onDraft={change => setDrafts(now => ({ ...now, [current]: change(now[current] ?? EMPTY) }))} />
        : <p className="opening note" role="status">Opening the conversation…</p>}
    </main>
    {chat && filesOpen && (wide
      ? <aside className="side-files" aria-label="Files">{files(() => setFilesOpen(false))}</aside>
      : <Drawer side="right" label="Files" onClose={() => setFilesOpen(false)}>{files}</Drawer>)}
    {narrow && menuOpen && <Drawer side="left" label="Menu" onClose={() => setMenuOpen(false)}>{sidebar}</Drawer>}
  </div>;
}
