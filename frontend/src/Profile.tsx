// My profile: who is signed in, the personal keys for each service, whether the
// chats are included in JüNA's evaluations, and light or dark.

import { useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { ArrowLeft, CircleAlert, CircleCheck, CircleDashed, TriangleAlert } from 'lucide-react';
import { ApiError, isSignedOut, reasonFor, removeKey, saveKey, setSharing, type Evaluation, type KeyStatus, type Keys, type Service, type User } from './api';
import { ConnectBlablador, type ApprovalFlow } from './Blablador';
import { chooseScheme, useDeviceScheme, useScheme, type Scheme } from './scheme';
import { Confirm } from './ui';

const SERVICES: { id: Service; name: string; use: string }[] = [
  { id: 'blablador', name: 'Blablador', use: 'Provides the AI models. Required to chat.' },
  { id: 'tavily', name: 'Tavily', use: 'Lets JüNA search the web. Optional.' },
  { id: 'context7', name: 'Context7', use: 'Lets JüNA read current software documentation. Optional.' },
];
const nameOf = (service: Service) => SERVICES.find(item => item.id === service)!.name;
const BLABLADOR_TOKENS = 'https://token.blablador.fz-juelich.de/tokens/new?name=J%C3%BCNA%20Chatbot&days=365';
const BLABLADOR_GUIDE = 'https://sdlaml.pages.jsc.fz-juelich.de/ai/guides/blablador_api_access/';

export function Profile({ user, approval, onKeys, onEvaluation, onExpired, onBack }: {
  user: User; approval: ApprovalFlow; onKeys: (keys?: Keys) => void; onEvaluation: (evaluation: Evaluation) => void;
  onExpired: () => void; onBack: () => void;
}) {
  const [checking, setChecking] = useState<Service | null>(null);
  const [problems, setProblems] = useState<Partial<Record<Service, string>>>({});
  const [news, setNews] = useState('');
  const [removing, setRemoving] = useState<Service | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  // Arriving here moves the focus too, so a screen reader starts with the new page.
  useEffect(() => heading.current!.focus(), []);

  const change = async (service: Service, request: () => Promise<Keys>, done: string) => {
    setChecking(service);
    setNews('');
    try {
      onKeys(await request());
      setProblems(now => ({ ...now, [service]: undefined }));
      setNews(done);
      return true;
    } catch (error) {
      if (isSignedOut(error)) onExpired();
      else setProblems(now => ({ ...now, [service]: reasonFor(error) }));
      if (error instanceof ApiError) onKeys(); // for example: the service's address changed meanwhile
      return false;
    } finally {
      setChecking(null);
    }
  };

  const save = async (service: Service, event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    const field = form.elements.namedItem('key') as HTMLInputElement;
    const key = field.value.trim();
    // A key is a secret: it does not stay in the page, also not after a refusal.
    form.reset();
    if (!await change(service, () => saveKey(service, key, user.credentials[service].endpoint), `Your ${nameOf(service)} key was checked and saved.`)) return field.focus();
    const details = form.closest('details')!;
    details.open = false;
    details.querySelector('summary')!.focus();
  };

  return <div className="page"><div className="column profile">
    <button type="button" className="button small" onClick={onBack}><ArrowLeft aria-hidden />Back to chat</button>
    <h1 ref={heading} tabIndex={-1}>My profile</h1>
    <dl>
      <dt>Name</dt><dd>{user.display_name || 'Not provided'}</dd>
      <dt>Email</dt><dd>{user.email || 'Not provided'}</dd>
    </dl>
    <p className="note">These details come from iffLogin.</p>

    <h2>Connected services</h2>
    <p className="note">Keys are stored encrypted. Removing a key here deletes JüNA’s copy. To make the key itself useless, revoke it at its provider.</p>
    <p className="notice" role="status">{news && <><CircleCheck aria-hidden />{news}</>}</p>
    <ul className="services">{SERVICES.map(({ id, name, use }) => {
      const status = user.credentials[id], problem = problems[id];
      const waiting = id === 'blablador' && approval.state.step === 'waiting';
      return <li key={id} aria-labelledby={`service-${id}`}>
        <div><h3 id={`service-${id}`}>{name}</h3><p>{use}</p></div>
        <KeyState status={status} />
        <div className="service-actions">
          {id === 'blablador' && <>
            {status.saved && !waiting && <p className="note">Reconnecting replaces the saved key. Blablador then offers to revoke your old keys.</p>}
            <ConnectBlablador approval={approval} saved={status.saved} />
          </>}
          {!waiting && <details>
            <summary>{id === 'blablador' ? 'Enter a key yourself' : status.saved ? 'Replace key' : 'Add key'}</summary>
            {id === 'blablador' && <p className="note">
              <a href={BLABLADOR_TOKENS} target="_blank" rel="noreferrer">Create a key</a> · <a href={BLABLADOR_GUIDE} target="_blank" rel="noreferrer">How it works</a></p>}
            <form aria-labelledby={`service-${id}`} onSubmit={event => void save(id, event)}>
              <label htmlFor={`key-${id}`}>{name} API key</label>
              <div className="row">
                <input id={`key-${id}`} name="key" type="password" required maxLength={4096}
                  autoComplete="off" autoCapitalize="none" autoCorrect="off" spellCheck={false}
                  aria-invalid={!!problem} aria-describedby={problem ? `problem-${id}` : undefined}
                  onInput={() => setProblems(now => ({ ...now, [id]: undefined }))} />
                <button type="submit" className="button" disabled={checking === id}>{checking === id ? 'Checking…' : 'Check and save'}</button>
              </div>
            </form>
          </details>}
          {status.saved && !waiting && <button type="button" className="button small" disabled={checking === id} onClick={() => setRemoving(id)}>Remove key</button>}
        </div>
        {problem && <p className="problem" id={`problem-${id}`}><TriangleAlert aria-hidden />{problem}</p>}
      </li>;
    })}</ul>

    {user.evaluation.available && <>
      <h2>Help improve JüNA</h2>
      <Sharing evaluation={user.evaluation} onChange={onEvaluation} onExpired={onExpired} />
    </>}

    <h2>Appearance</h2>
    <Appearance />

    {removing && <Confirm title={`Remove your ${nameOf(removing)} key?`} action="Remove key" onClose={() => setRemoving(null)}
      text={removing === 'blablador' ? 'You cannot chat until you connect Blablador again.' : 'JüNA stops using this service until you add a key again.'}
      onConfirm={() => {
        const service = removing;
        setRemoving(null);
        void change(service, () => removeKey(service, user.credentials[service].endpoint), `Your ${nameOf(service)} key was removed.`);
      }} />}
  </div></div>;
}

const day = (moment: string) => new Date(moment).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });

function KeyState({ status }: { status: KeyStatus }) {
  const checked = status.validated_at && day(status.validated_at);
  if (status.available) return <p className="service-state" data-state="ok"><CircleCheck aria-hidden />Connected<small>checked {checked}</small></p>;
  if (status.saved) return <p className="service-state" data-state="broken"><CircleAlert aria-hidden />Saved key cannot be used</p>;
  return <p className="service-state" data-state="none"><CircleDashed aria-hidden />Not connected</p>;
}

/** HTML's switch attribute, which React's types do not list yet. */
const SWITCH = { switch: '' } as object;

/** One switch, saved as soon as it changes. Off unless the user turns it on. */
function Sharing({ evaluation, onChange, onExpired }: {
  evaluation: Evaluation; onChange: (evaluation: Evaluation) => void; onExpired: () => void;
}) {
  const id = useId();
  const box = useRef<HTMLInputElement>(null);
  const saving = useRef(false);
  const [news, setNews] = useState('');
  const [problem, setProblem] = useState('');

  // Shows the saved setting, unless a change is being saved.
  useEffect(() => { if (!saving.current) box.current!.checked = evaluation.sharing; }, [evaluation.sharing]);

  // The browser's own `change` event, not React's onChange: React hears a checkbox change only
  // through a click, and the switch polyfill reports a drag of the switch without one.
  useEffect(() => {
    const input = box.current!;
    const changed = async () => {
      const sharing = input.checked;
      if (saving.current) {
        input.checked = !sharing; // one change at a time
        return;
      }
      saving.current = true;
      setNews('');
      setProblem('');
      try {
        onChange(await setSharing(sharing));
        setNews(sharing ? 'Turned on. It applies from your next message.' : 'Turned off. Your existing records are being deleted.');
      } catch (error) {
        input.checked = !sharing;
        if (isSignedOut(error)) onExpired();
        else setProblem(reasonFor(error));
      } finally {
        saving.current = false;
      }
    };
    input.addEventListener('change', changed);
    return () => input.removeEventListener('change', changed);
  }, [onChange, onExpired]);

  return <div className="sharing">
    <label htmlFor={`${id}-box`}>
      <input ref={box} id={`${id}-box`} type="checkbox" {...SWITCH} defaultChecked={evaluation.sharing}
        aria-describedby={`${id}-about${problem ? ` ${id}-problem` : ''}`} />
      Include my chats in JüNA’s evaluations
    </label>
    <div id={`${id}-about`} className="sharing-about">
      <p>When this is on, each of your chat requests is recorded in full: your messages, the text of files you attach,
        JüNA’s answers and every step its agents took. The JüNA team uses these records for in-depth evaluations of its
        agents, including automatic quality checks by AI models on Blablador, the same service that runs JüNA’s models.</p>
      <p>Before anything is stored, keys, passwords and images are removed, and your name is replaced by a code. Only the
        JüNA team has access. The records stay on JüNA’s own server at Forschungszentrum Jülich and are deleted
        automatically 30 days after each request (cleanup can take a few days longer).</p>
      <p>Off unless you turn it on. You can turn it off at any time: recording stops at once, and your existing records
        are deleted right away. Leftover copies in the server’s storage are removed on the regular 30-day schedule.</p>
    </div>
    <p className="note">{evaluation.sharing && evaluation.since ? `On since ${day(evaluation.since)}` : 'Off'}</p>
    <p className="notice" role="status">{news && <><CircleCheck aria-hidden />{news}</>}</p>
    {problem && <p className="problem" id={`${id}-problem`} role="alert"><TriangleAlert aria-hidden />{problem}</p>}
  </div>;
}

/** Three choices; most people keep the first. */
function Appearance() {
  const scheme = useScheme(), device = useDeviceScheme();
  const choices: { value: Scheme; label: string }[] = [
    { value: '', label: `Same as my device (${device} now)` }, { value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' },
  ];
  return <fieldset className="segments">
    <legend className="hidden">Light or dark</legend>
    {choices.map(({ value, label }) => <label key={value}>
      <input type="radio" name="scheme" checked={scheme === value} onChange={() => chooseScheme(value)} />{label}
    </label>)}
  </fieldset>;
}
