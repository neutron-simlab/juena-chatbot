// Light or dark: the device decides, unless the user chose one on the profile page.
// A short script in index.html applies the stored choice before anything is drawn;
// style.css follows the <meta name="color-scheme"> it sets.

import { useEffect, useState } from 'react';

const KEY = 'color-scheme';
/** An empty string: the same as the device. */
export type Scheme = '' | 'light' | 'dark';

const meta = () => document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]')!;
function stored(): Scheme {
  try {
    const value = localStorage.getItem(KEY);
    return value === 'light' || value === 'dark' ? value : '';
  } catch {
    return ''; // the browser blocks storage for this site
  }
}

function apply(scheme: Scheme) {
  meta().content = scheme || 'light dark';
}

export function chooseScheme(scheme: Scheme) {
  try {
    if (scheme) localStorage.setItem(KEY, scheme); else localStorage.removeItem(KEY);
  } catch {
    // Not kept for the next visit, but still shown now.
  }
  apply(scheme);
  dispatchEvent(new Event(CHANGED));
}
const CHANGED = 'color-scheme-changed';

/** The choice, kept up to date when it changes here or in another tab. */
export function useScheme() {
  const [scheme, setScheme] = useState(stored);
  useEffect(() => {
    const update = () => setScheme(stored());
    addEventListener(CHANGED, update);
    addEventListener('storage', update);
    return () => { removeEventListener(CHANGED, update); removeEventListener('storage', update); };
  }, []);
  return scheme;
}

const DARK = matchMedia('(prefers-color-scheme: dark)');
/** What the device uses at the moment; it may switch with the time of day. */
export function useDeviceScheme() {
  const [dark, setDark] = useState(DARK.matches);
  useEffect(() => {
    const update = () => setDark(DARK.matches);
    DARK.addEventListener('change', update);
    return () => DARK.removeEventListener('change', update);
  }, []);
  return dark ? 'dark' : 'light';
}

// A choice made in another tab applies here too, also while the profile is closed.
addEventListener('storage', event => { if (event.key === KEY || event.key === null) apply(stored()); });

/** Whether the page is dark now, by the user's choice or the device's. */
export function useDark() {
  const scheme = useScheme(), device = useDeviceScheme();
  return (scheme || device) === 'dark';
}
