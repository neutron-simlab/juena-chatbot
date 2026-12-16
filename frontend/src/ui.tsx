// Small shared pieces built on the browser's own menu, dialog and drawer support.

import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { MoreHorizontal } from 'lucide-react';

function useMedia(query: MediaQueryList) {
  const [matches, setMatches] = useState(query.matches);
  useEffect(() => {
    const update = () => setMatches(query.matches);
    query.addEventListener('change', update);
    return () => query.removeEventListener('change', update);
  }, []);
  return matches;
}
const NARROW = matchMedia('(max-width: 56rem)');
const WIDE = matchMedia('(min-width: 72rem)');
/** True on phones and narrow windows, where side panels become drawers. */
export const useNarrow = () => useMedia(NARROW);
/** True where the files fit beside the menu and the conversation. */
export const useWide = () => useMedia(WIDE);

type MenuItem = { label: string; hint?: string; icon: ReactNode; danger?: boolean; onSelect: () => void };

/** Firefox cannot attach a popover to its button in CSS yet, so it is placed here. */
export function placeAt(trigger: HTMLElement, popover: HTMLElement, align: 'start' | 'end') {
  if (CSS.supports('position-area: block-end')) return;
  const box = trigger.getBoundingClientRect(), gap = 4;
  const below = box.bottom + gap + popover.offsetHeight <= innerHeight;
  popover.style.left = `${Math.max(8, align === 'start' ? box.left : box.right - popover.offsetWidth)}px`;
  popover.style.top = `${below ? box.bottom + gap : box.top - gap - popover.offsetHeight}px`;
}

// Chrome and Edge move between menu items with the arrow keys themselves
// (`focusgroup`). Elsewhere the roles and the keys are added here.
const NATIVE_KEYS = 'focusGroup' in HTMLElement.prototype;
const NATIVE_COMMANDS = 'commandForElement' in HTMLButtonElement.prototype;

export function Menu({ label, items, children, icon = <MoreHorizontal aria-hidden />, className = 'icon-button', align = 'end', disabled }: {
  label: string; items: MenuItem[]; children?: ReactNode; icon?: ReactNode; className?: string; align?: 'start' | 'end'; disabled?: boolean;
}) {
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLDivElement>(null);
  const byKeyboard = useRef(false);
  const [open, setOpen] = useState(false);
  const buttons = () => [...popover.current!.querySelectorAll('button')];

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Tab') popover.current!.hidePopover();
    const keys = ['ArrowDown', 'ArrowUp', 'Home', 'End'];
    if (NATIVE_KEYS && event.key.startsWith('Arrow') || !keys.includes(event.key)) return;
    const all = buttons();
    const at = all.indexOf(document.activeElement as HTMLButtonElement);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? all.length - 1
      : (at + (event.key === 'ArrowUp' ? -1 : 1) + all.length) % all.length;
    event.preventDefault();
    all[next].focus();
  };

  return <>
    <button ref={trigger} id={`${id}-trigger`} type="button" className={className} disabled={disabled} aria-label={children ? undefined : label}
      aria-haspopup="menu" aria-expanded={open}
      {...{ commandfor: id, command: 'toggle-popover' } as object}
      onPointerDown={() => { byKeyboard.current = false; }}
      onClick={() => { if (!NATIVE_COMMANDS) popover.current!.togglePopover(); }}
      onKeyDown={event => {
        byKeyboard.current = true;
        if (event.key !== 'ArrowDown') return;
        event.preventDefault();
        if (open) buttons()[0].focus(); else trigger.current!.click();
      }}>
      {children ?? icon}
    </button>
    <div ref={popover} id={id} popover="auto" className="menu" data-align={align} onKeyDown={onKeyDown}
      onToggle={event => {
        const opened = event.newState === 'open';
        setOpen(opened);
        if (opened) placeAt(trigger.current!, popover.current!, align);
        if (opened && byKeyboard.current) buttons()[0].focus();
      }}>
      <div {...{ focusgroup: 'menu nomemory' } as object} role={NATIVE_KEYS ? undefined : 'menu'} aria-labelledby={`${id}-trigger`}>
        {items.map(item => <button key={item.label} type="button" role={NATIVE_KEYS ? undefined : 'menuitem'}
          className={item.danger ? 'danger' : undefined}
          onClick={() => { popover.current!.hidePopover(); item.onSelect(); }}>
          {item.icon}<span>{item.label}{item.hint && <small>{item.hint}</small>}</span>
        </button>)}
      </div>
    </div>
  </>;
}

/** Ask before something that cannot be undone. Cancel comes first, so it has the focus. */
export function Confirm({ title, text, action, onConfirm, onClose }: {
  title: string; text: string; action: string; onConfirm: () => void; onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useId();
  // A layout effect closes the dialog while it is still on the page. Only then
  // does the browser put the focus back where it was.
  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);
  return <dialog ref={dialog} className="confirm" aria-labelledby={heading} onCancel={onClose}>
    <h1 id={heading}>{title}</h1>
    <p>{text}</p>
    <div className="row end">
      <button type="button" className="button" onClick={onClose}>Cancel</button>
      <button type="button" className="button danger" onClick={onConfirm}>{action}</button>
    </div>
  </dialog>;
}

const twoFrames = () => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));

/**
 * A side panel for narrow screens. The sheet and an empty page-wide spacer sit
 * side by side in a scroller, so the browser itself handles swiping it away.
 */
export function Drawer({ side, label, onClose, children }: {
  side: 'left' | 'right'; label: string; onClose: () => void; children: (close: () => void) => ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const sheet = useRef<HTMLDivElement>(null);
  const closed = () => side === 'left' ? scroller.current!.scrollWidth : 0;
  const opened = () => side === 'left' ? 0 : scroller.current!.scrollWidth;
  const close = () => scroller.current!.scrollTo({ left: closed() });

  useLayoutEffect(() => {
    const element = dialog.current!;
    let seen = false;
    element.showModal();
    scroller.current!.scrollTo({ left: closed(), behavior: 'instant' });
    void twoFrames().then(() => scroller.current?.scrollTo({ left: opened() }));
    const observer = new IntersectionObserver(entries => {
      const visible = entries.at(-1)!.intersectionRatio;
      if (visible > 0.5) seen = true;
      if (seen && visible < 0.01) onClose();
    }, { root: element, threshold: [0, 0.01, 0.6, 1] });
    observer.observe(sheet.current!);
    return () => { observer.disconnect(); element.close(); };
  }, []);

  return <dialog ref={dialog} className="drawer" data-side={side} aria-label={label}
    onCancel={event => { event.preventDefault(); close(); }}
    onClick={event => { if (!sheet.current!.contains(event.target as Node)) close(); }}>
    <div ref={scroller} className="drawer-scroller">
      <div ref={sheet} className="drawer-sheet">{children(close)}</div>
    </div>
  </dialog>;
}
