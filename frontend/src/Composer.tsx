import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react';
import { ArrowUp, Check, ChevronDown, FileCode, FileText, Plus, Square, TriangleAlert, X } from 'lucide-react';
import type { Config, Option, Settings, Uploads } from './api';
import { useMentions } from './Mentions';
import { Menu, placeAt } from './ui';

export type Draft = { text: string; files: File[] };
export const EMPTY: Draft = { text: '', files: [] };

const ending = (name: string) => name.slice(name.lastIndexOf('.')).toLowerCase();
const megabytes = (bytes: number) => `${Number((bytes / 1024 / 1024).toFixed(1))} MB`;

/** Says right away what the API would refuse after the upload. */
export function uploadProblem(files: File[], limits: Uploads) {
  if (files.length > limits.max_files) return `You can send at most ${limits.max_files} files with one message.`;
  for (const { name, size } of files) {
    const binary = limits.binary_suffixes.includes(ending(name));
    const limit = binary ? limits.max_binary_bytes : limits.max_text_bytes;
    if (!binary && !limits.text_suffixes.includes(ending(name))) return `JüNA cannot read this type of file: ${name}`;
    if (size > limit) return `${name} has ${megabytes(size)}. The limit for this type is ${megabytes(limit)}.`;
  }
  const total = files.reduce((sum, file) => sum + file.size, 0);
  return total > limits.max_total_bytes ? `The files have ${megabytes(total)} together. The limit is ${megabytes(limits.max_total_bytes)}.` : '';
}

function Choices({ legend, options, value, onChange }: { legend: string; options: Option[]; value: string; onChange: (id: string) => void }) {
  return <fieldset><legend>{legend}</legend>
    {options.map(({ id, name }) => <label key={id} className="choice">
      <input type="radio" name={legend} checked={id === value} onChange={() => onChange(id)} />
      <span>{name}</span>{id === value && <Check aria-hidden />}
    </label>)}
  </fieldset>;
}

/** One button for both settings, so the message box stays a single line. */
function ModelPicker({ config, settings, onChange }: { config: Config; settings: Settings; onChange: (settings: Settings) => void }) {
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  return <>
    <button ref={trigger} type="button" className="picker" popoverTarget={id}>
      <span className="hidden">Thinking level and model: </span>{config.levels.find(level => level.id === settings.level)?.name}<ChevronDown aria-hidden />
    </button>
    <div ref={panel} id={id} popover="auto" className="menu" data-align="end"
      onToggle={event => { if (event.newState === 'open') placeAt(trigger.current!, panel.current!, 'end'); }}>
      <Choices legend="Thinking level" options={config.levels} value={settings.level} onChange={level => onChange({ ...settings, level })} />
      <Choices legend="Model" options={config.models} value={settings.model} onChange={model => onChange({ ...settings, model })} />
    </div>
  </>;
}

/**
 * The message box. While an answer runs it takes corrections for that answer.
 *
 * `state`: "ready" for a question; "preparing" while a correction cannot be
 * taken yet; "running"; "stopping" until JüNA confirms the stop.
 * `thread` is missing while JüNA does not know the conversation.
 */
export function Composer({ thread, config, settings, draft, state, isNew, onSettings, onDraft, onSend, onStop, onExpired }: {
  thread?: string; config: Config; settings: Settings; draft: Draft; state: 'ready' | 'preparing' | 'running' | 'stopping'; isNew: boolean;
  onSettings: (settings: Settings) => void; onDraft: (draft: Draft) => void; onSend: () => void; onStop: () => void; onExpired: () => void;
}) {
  const [over, setOver] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const live = state !== 'ready';
  const { text, files } = draft;
  const { uploads, max_message_chars: limit } = config;

  const refusal = text.length > limit ? `Your message has ${text.length.toLocaleString('en')} characters. The limit is ${limit.toLocaleString('en')}.` : uploadProblem(files, uploads);
  const mentions = useMentions({ enabled: config.analysis && !live, thread, field, text, onText: text => onDraft({ text, files }), onExpired });
  const blocked = !text.trim() || !!refusal || state === 'preparing' || state === 'stopping';

  const pick = (endings: string[]) => {
    picker.current!.accept = endings.join();
    picker.current!.click();
  };
  const attach = (list: FileList | null) => {
    const added = [...list ?? []];
    // A file picked again replaces the one with the same name.
    if (added.length) onDraft({ text, files: [...files.filter(file => !added.some(item => item.name === file.name)), ...added] });
  };

  // A new chat starts with the cursor in the box. It also has to be put back after
  // the first message, which replaces the start screen. Not on touch screens,
  // where this would open the keyboard over the page.
  useEffect(() => {
    if ((isNew || document.activeElement === document.body) && matchMedia('(pointer: fine)').matches) field.current!.focus();
  }, []);

  // The box grows with its text. Browsers without `field-sizing` need help.
  useLayoutEffect(() => {
    if (CSS.supports('field-sizing: content')) return;
    field.current!.style.blockSize = 'auto';
    field.current!.style.blockSize = `${field.current!.scrollHeight}px`;
  }, [text]);

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (mentions.onKeyDown(event) || event.key !== 'Enter' || event.shiftKey) return;
    event.preventDefault();
    // Enter also confirms a word in Japanese, Chinese or Korean input. Do not
    // send then; Safari reports that only through the old keyCode.
    if (event.nativeEvent.isComposing || event.keyCode === 229) return;
    form.current!.requestSubmit();
  };

  return <>
    {refusal && <p className="problem" role="alert"><TriangleAlert aria-hidden />{refusal}</p>}
    <form ref={form} className="composer" data-over={over || undefined}
      onSubmit={event => { event.preventDefault(); if (!blocked) onSend(); }}
      onDragOver={event => { if (!live && event.dataTransfer.types.includes('Files')) { event.preventDefault(); setOver(true); } }}
      onDragLeave={() => setOver(false)}
      onDrop={event => { if (over) { event.preventDefault(); setOver(false); attach(event.dataTransfer.files); } }}>
      {files.length > 0 && <ul className="chips" aria-label="Attached files">
        {files.map(file => <li key={file.name} className="chip">{file.name}
          <button type="button" aria-label={`Remove ${file.name}`} onClick={() => onDraft({ text, files: files.filter(item => item !== file) })}><X aria-hidden /></button>
        </li>)}
      </ul>}
      <input ref={picker} type="file" multiple hidden onChange={event => { attach(event.target.files); event.target.value = ''; }} />
      {mentions.list}
      <div className="composer-line">
        <Menu label="Add a file" icon={<Plus aria-hidden />} className="round add" align="start" disabled={live} items={[
          { label: 'Add files or code', hint: 'Data, scripts and TIFF images', icon: <FileCode aria-hidden />, onSelect: () => pick([...uploads.text_suffixes, ...uploads.binary_suffixes.filter(item => item !== '.pdf')]) },
          { label: 'Add PDF', hint: 'Papers, manuals and reports', icon: <FileText aria-hidden />, onSelect: () => pick(['.pdf']) },
        ]} />
        <label className="hidden" htmlFor="message">{live ? 'Guide JüNA while it works' : 'Message'}</label>
        <textarea id="message" ref={field} rows={1} value={text} onKeyDown={onKeyDown} placeholder={live ? 'Guide JüNA' : 'Ask JüNA'}
          {...mentions.field} onSelect={event => mentions.follow(event.currentTarget)} onBlur={mentions.close}
          onChange={event => { onDraft({ text: event.target.value, files }); mentions.follow(event.target); }} />
        {live
          ? <button type="button" className="button stop" disabled={state === 'stopping'} onClick={onStop}><Square aria-hidden />{state === 'stopping' ? 'Stopping…' : 'Stop'}</button>
          : <ModelPicker {...{ config, settings }} onChange={onSettings} />}
        <button type="submit" className="round send" aria-label={live ? 'Send guidance' : 'Send'} disabled={blocked}><ArrowUp aria-hidden /></button>
      </div>
    </form>
  </>;
}
