// My profile: who is signed in, the personal keys for each service, and light or dark.

import { useEffect, useRef, useState, type FormEvent } from 'react';
import { ArrowLeft, CircleAlert, CircleCheck, CircleDashed, TriangleAlert } from 'lucide-react';
import { ApiError, isSignedOut, reasonFor, removeKey, saveKey, type KeyStatus, type Keys, type Service, type User } from './api';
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

export function Profile({ user, approval, onKeys, onExpired, onBack }: {
  user: User; approval: ApprovalFlow; onKeys: (keys?: Keys) => void; onExpired: () => void; onBack: () => void;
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

function KeyState({ status }: { status: KeyStatus }) {
  const checked = status.validated_at && new Date(status.validated_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
  if (status.available) return <p className="service-state" data-state="ok"><CircleCheck aria-hidden />Connected<small>checked {checked}</small></p>;
  if (status.saved) return <p className="service-state" data-state="broken"><CircleAlert aria-hidden />Saved key cannot be used</p>;
  return <p className="service-state" data-state="none"><CircleDashed aria-hidden />Not connected</p>;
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
