import '@fontsource/jost/latin-400.css';
import '@fontsource/jost/latin-500.css';
import '@fontsource/jost/latin-600.css';
import '@fontsource/jost/latin-ext-400.css';
import '@fontsource/ibm-plex-sans/latin-400.css';
import '@fontsource/ibm-plex-sans/latin-400-italic.css';
import '@fontsource/ibm-plex-sans/latin-600.css';
import '@fontsource/ibm-plex-sans/latin-ext-400.css';
import '@fontsource/ibm-plex-sans/greek-400.css';
import './style.css';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';

// The Back button can bring this page back exactly as it was left. After a
// sign-out that would show the conversations to the next person, so ask again.
addEventListener('pageshow', event => { if (event.persisted) location.reload(); });

// Settings that apply at once are switches, `<input type="checkbox" switch>`. Only Safari draws one
// itself; elsewhere a small polyfill does, and switches stay hidden until its styles arrive (style.css).
if ('switch' in HTMLInputElement.prototype) document.documentElement.classList.add('native-switch');
// @ts-expect-error: the package ships no types, and nothing is used from it.
else void import('input-switch-polyfill');

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
