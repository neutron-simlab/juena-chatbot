import type { ReactNode } from 'react';
import type { Config } from './api';

/** The logo and a few centred lines: everything shown to somebody who is not signed in. */
export function Front({ title, children }: { title: string; children: ReactNode }) {
  return <main className="front">
    <img src={`${import.meta.env.BASE_URL}logo.png`} alt="" width="72" height="72" />
    <h1>{title}</h1>
    {children}
  </main>;
}

export function SignIn({ config, expired }: { config: Config; expired: boolean }) {
  const route = config.development_sign_in ? '/auth/dev-login' : '/auth/login';
  const back = encodeURIComponent(location.origin + import.meta.env.BASE_URL);
  return <Front title="JüNA">
    <p>Ask about neutron science, search the code your group uses, and run analysis on your own data.</p>
    {expired && <p role="status"><strong>Your session has ended. Please sign in again.</strong></p>}
    <a className="button primary" href={`${route}?return_to=${back}`}>
      {config.development_sign_in ? 'Sign in (development)' : 'Sign in with iffLogin'}
    </a>
    <p className="note">{config.development_sign_in
      ? 'Development mode: nobody’s identity is checked. Anyone who reaches this page is signed in as the local developer.'
      : 'After signing in, you can connect your personal Blablador account, which provides the AI models.'}</p>
  </Front>;
}
