import { lazy, Suspense, useEffect, useState } from 'react';
import { Inbox, LoaderCircle, TriangleAlert } from 'lucide-react';
import { getResearch, isSignedOut, reasonFor, type Config, type Research, type Settings, type User } from './api';
import { ConnectBlablador, type ApprovalFlow } from './Blablador';
import { Composer, EMPTY, type Draft } from './Composer';
import { isLive, type Turn } from './conversation';
import { MOST_AT_ONCE, type useConversations } from './useConversations';

const loadThread = () => import('./Thread');
const Thread = lazy(() => loadThread().then(({ Thread }) => ({ default: Thread })));
/** Fetches the formula code while the user is still typing the first question. */
export const prepareThread = () => void loadThread();

const COLLECT = 'Collect the finished background research.';

/** Asks every 15 seconds whether research that runs on its own has finished. */
function useResearch(thread: string, known: boolean, live: boolean) {
  const [research, setResearch] = useState<Research>({ running: 0, ready: 0 });
  useEffect(() => {
    if (!known) return;
    const look = () => getResearch(thread).then(setResearch, () => {}); // the next look may work again
    void look();
    const timer = setInterval(look, 15_000);
    return () => clearInterval(timer);
  }, [thread, known, live]);
  return research;
}

/** One conversation, or the start screen while it has no question yet. */
export function Chat({ thread, turns, conversations, config, user, settings, draft, approval, onSettings, onDraft, onProfile, onExpired }: {
  thread: string; turns: Turn[]; conversations: ReturnType<typeof useConversations>;
  config: Config; user: User; settings: Settings; draft: Draft; approval: ApprovalFlow;
  onSettings: (settings: Settings) => void; onDraft: (change: (draft: Draft) => Draft) => void; onProfile: () => void; onExpired: () => void;
}) {
  const [problem, setProblem] = useState('');
  const last = turns.at(-1);
  // When the new page owns the home address, Streamlit is available under /classic/.
  const previous = import.meta.env.BASE_URL === '/' ? '/classic/' : config.streamlit_url;
  const live = isLive(last);
  // The API knows a conversation once it has accepted its first question.
  const known = turns.some(turn => turn.runId || turn.state === 'completed');
  const research = useResearch(thread, known, live);

  const attempt = (request: Promise<unknown>) => request.then(() => setProblem(''), error => isSignedOut(error) ? onExpired() : setProblem(reasonFor(error)));
  /** Starts an answer, unless too many are running already. */
  const begin = (start: () => void) => {
    const full = conversations.running.length >= MOST_AT_ONCE;
    setProblem(full ? `${MOST_AT_ONCE} other conversations are still being answered. Please wait until one is finished.` : '');
    if (!full) start();
    return !full;
  };
  const send = (text: string, files: File[] = []) => begin(() => conversations.send(thread, text, files));
  const onSend = () => {
    const text = draft.text.trim();
    // A correction stays in the box until JüNA has confirmed it. The user may have typed on by then.
    if (live) void attempt(conversations.guide(thread, text).then(() => onDraft(now => now.text.trim() === text ? EMPTY : now)));
    else if (send(text, draft.files)) onDraft(() => EMPTY);
  };

  const noWebSearch = !user.credentials.tavily.available && <p className="note caution"><TriangleAlert aria-hidden /><span>
    Web search is off. Answers about neutron science come from memory and can be wrong. <button type="button" className="link" onClick={onProfile}>Add a Tavily key</button></span></p>;
  const composer = <>{noWebSearch}<Composer {...{ config, settings, draft, onSettings, onSend, onExpired }} thread={known ? thread : undefined} isNew={!turns.length} onDraft={draft => onDraft(() => draft)}
    state={!live ? 'ready' : last!.state === 'running' ? 'running' : last!.state === 'preparing' ? 'preparing' : 'stopping'}
    onStop={() => void attempt(conversations.stop(thread))} /></>;
  const refusal = problem && <p className="problem" role="alert"><TriangleAlert aria-hidden />{problem}</p>;
  const connect = <div className="connect">
    <p>Connect Blablador to start chatting. It provides JüNA’s AI models, and you only do this once.</p>
    <ConnectBlablador approval={approval} saved={user.credentials.blablador.saved} />
    {approval.state.step !== 'waiting' && <p className="note">Already have a key? <button type="button" className="link" onClick={onProfile}>Enter it in My profile</button></p>}
  </div>;

  if (!turns.length) return <div className="welcome"><div className="column">
    <h1>What are you working on?</h1>
    {refusal}
    {user.chat_ready ? composer : connect}
    {user.chat_ready && <ul className="starters" aria-label="Suggestions">{config.starters.map(item => <li key={item.label}>
      <button type="button" onClick={() => send(item.prompt)}>{item.label}</button></li>)}</ul>}
  </div></div>;

  return <Suspense>
    <Thread turns={turns}
      onAnswer={(ask, text) => begin(() => conversations.answer(thread, ask, text))}
      onRetry={() => begin(() => conversations.retry(thread))}
      onReuse={text => onDraft(now => ({ ...now, text }))}>
      {research.ready > 0 && !live && !last!.ask
        ? <p className="research"><Inbox aria-hidden />{research.ready === 1 ? 'A background search has finished.' : `${research.ready} background searches have finished.`}
            <button type="button" className="button small" onClick={() => send(COLLECT)}>Add to chat</button></p>
        : research.running > 0 && <p className="research"><LoaderCircle className="spin" aria-hidden />{research.running === 1 ? 'A background search is running.' : `${research.running} background searches are running.`}</p>}
      {refusal}
      {!user.chat_ready ? connect
        : last!.needsApproval ? <p className="note">This older conversation waits for you to allow a command. Please do that in the <a href={`${previous}?thread=${encodeURIComponent(thread)}`}>previous version of JüNA</a>.</p>
        : (!last!.ask || live) && composer}
    </Thread>
  </Suspense>;
}
