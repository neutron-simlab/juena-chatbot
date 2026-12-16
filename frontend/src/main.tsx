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

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
