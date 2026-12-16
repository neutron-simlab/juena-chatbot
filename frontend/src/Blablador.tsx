// Connecting a personal Blablador account: the user approves a key on Blablador's
// page, and JüNA collects and saves it. Shown in an empty chat and on the profile page.

import { useEffect, useState } from 'react';
import { ExternalLink, LoaderCircle } from 'lucide-react';
import { ApiError, isSignedOut, pollApproval, reasonFor, startApproval } from './api';

type State =
  | { step: 'ready'; outcome?: { text: string; failed: boolean } }
  | { step: 'starting' }
  | { step: 'waiting'; code: string; url: string; checking: boolean };

const sleep = (ms: number) => new Promise(done => setTimeout(done, ms));
// The open request is remembered for this browser tab, so it survives a reload and
// the way to Blablador's page and back. The code and the address are not secret.
const KEPT = 'blablador-approval';
function remembered(): State {
  try {
    const { code, url } = JSON.parse(sessionStorage.getItem(KEPT)!);
    return { step: 'waiting', code, url, checking: false };
  } catch {
    return { step: 'ready' }; // nothing is open, or the browser blocks storage for this site
  }
}
function remember(state: State) {
  try {
    if (state.step === 'waiting') sessionStorage.setItem(KEPT, JSON.stringify({ code: state.code, url: state.url }));
    else sessionStorage.removeItem(KEPT);
  } catch {
    // The approval still works as long as the page stays open.
  }
}
/** How often the page asks JüNA whether the user has approved. JüNA asks Blablador no faster than Blablador allows. */
const EVERY = 2000;

/**
 * Starts an approval and asks every two seconds how it stands. It lives at the top
 * of the page, so it keeps going while the user moves between chat and profile.
 */
export function useApproval({ onConnected, onExpired }: { onConnected: () => void; onExpired: () => void }) {
  const [state, setState] = useState<State>(remembered);
  const code = state.step === 'waiting' ? state.code : null;

  useEffect(() => remember(state), [code]);

  useEffect(() => {
    if (!code) return;
    let alive = true;
    const end = (text: string, failed = true) => { if (alive) setState({ step: 'ready', outcome: text ? { text, failed } : undefined }); };
    void (async () => {
      while (alive) {
        await sleep(EVERY);
        if (!alive) return;
        let status;
        try {
          status = await pollApproval(code);
        } catch (error) {
          if (!alive) return;
          if (isSignedOut(error)) return onExpired();
          if (error instanceof ApiError) return end(error.message);
          continue; // JüNA could not be reached this time; the request is still open there
        }
        if (!alive) return;
        if (status === 'approved') {
          onConnected();
          return end('Blablador is connected. You can start chatting.', false);
        }
        if (status === 'denied') return end('The approval was declined. You can try again.');
        if (status === 'expired') return end('This request has expired. Please connect again.');
        if (status === 'cancelled') return end('');
        setState(now => now.step === 'waiting' && now.code === code ? { ...now, checking: status === 'checking' } : now);
      }
    })();
    return () => { alive = false; };
  }, [code]);

  const start = async () => {
    setState({ step: 'starting' });
    try {
      const { user_code, approve_url } = await startApproval();
      setState({ step: 'waiting', code: user_code, url: approve_url, checking: false });
    } catch (error) {
      if (isSignedOut(error)) return onExpired();
      setState({ step: 'ready', outcome: { text: reasonFor(error), failed: true } });
    }
  };
  const cancel = () => {
    if (code) void pollApproval(code, true).catch(() => {}); // it also ends by itself after ten minutes
    setState({ step: 'ready' });
  };
  return { state, start, cancel };
}
export type ApprovalFlow = ReturnType<typeof useApproval>;

/** The button, then the code to compare and the link to Blablador's page. */
export function ConnectBlablador({ approval: { state, start, cancel }, saved }: { approval: ApprovalFlow; saved: boolean }) {
  const waiting = state.step === 'waiting';
  const status = waiting
    ? state.checking ? 'Approved. JüNA is checking the key with Blablador…' : 'Waiting for your approval. The request expires after 10 minutes.'
    : state.step === 'ready' ? state.outcome?.text : '';
  return <div className="approval" data-waiting={waiting || undefined}>
    {waiting ? <>
      <p>Check that Blablador’s page shows <strong>JüNA Chatbot</strong> and this code:</p>
      <p className="approval-code" id="approval-code">{state.code}</p>
      <p className="note">Choose <strong>Login with JSC</strong> if Blablador asks. For an institutional account, choose <strong>Helmholtz ID</strong>.</p>
      <div className="row">
        <a className="button primary" href={state.url} target="_blank" rel="noreferrer" aria-describedby="approval-code" autoFocus>
          <ExternalLink aria-hidden />Open approval page</a>
        <button type="button" className="button" onClick={cancel}>Cancel</button>
      </div>
    </> : <button type="button" className={saved ? 'button' : 'button primary'} disabled={state.step === 'starting'} onClick={() => void start()}>
      {saved ? 'Reconnect Blablador' : 'Connect Blablador'}
    </button>}
    {/* Always on the page, so that a screen reader announces each change. */}
    <p className="approval-status" role="status" data-failed={state.step === 'ready' && state.outcome?.failed || undefined}>
      {waiting && <LoaderCircle className="spin" aria-hidden />}{status}
    </p>
  </div>;
}
