import { useDeferredValue, useEffect, useRef, useState, type ReactNode } from 'react';
import { ArrowDown, Check, ChevronRight, Download, FileText, LoaderCircle, MessageCircleQuestion, Minus, RotateCcw, TriangleAlert, X } from 'lucide-react';
import { artifactAddress } from './api';
import { answerOf, foldLabel, isLive, stepGroups, workingLines, type Step, type Turn } from './conversation';
import type { Artifact, Guidance, Question } from './events';
import { RichText, ShortText, WithFormulas } from './RichText';

const ICONS = { running: <LoaderCircle className="spin" aria-hidden />, done: <Check aria-hidden />, failed: <X aria-hidden />, unfinished: <Minus aria-hidden />, note: <span /> };
const SPOKEN = { running: 'In progress: ', done: 'Done: ', failed: 'Failed: ', unfinished: 'Not finished: ', note: '' };
const GUIDANCE: Record<Guidance['status'], string> = { received: 'Guidance received', applied: 'Guidance applied', not_applied: 'Guidance came too late' };

const duration = (seconds: number) => seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`;

/** One step. Inside a specialist's group it needs no indent of its own: the group gives it. */
function StepLine({ step, live, grouped, children }: { step: Step; live: boolean; grouped?: boolean; children?: ReactNode }) {
  // Nothing runs once the answer has stopped, so a step left open must not keep spinning.
  const state = step.state === 'running' && !live ? 'unfinished' : step.state;
  return <li data-state={state} data-nested={(step.nested && !grouped) || undefined}>
    {ICONS[state]}<div><span className="hidden">{SPOKEN[state]}</span><ShortText text={step.label} /></div>
    {children}
  </li>;
}

/**
 * A specialist's steps, folded into one line that counts them and shows the latest, so the panel
 * stays short while several specialists work. Notes stay outside the fold, where they are seen.
 */
function SpecialistSteps({ inside, live }: { inside: Step[]; live: boolean }) {
  const steps = inside.filter(step => step.state !== 'note');
  const notes = inside.filter(step => step.state === 'note');
  const latest = steps.at(-1);
  return <>
    {latest && <details className="fold">
      <summary>
        <ChevronRight className="chevron" aria-hidden />{foldLabel(steps)}
        <span className="latest"><span className="hidden">, latest: </span><span aria-hidden> · </span><ShortText text={latest.label} /></span>
      </summary>
      <ol role="list">{steps.map((step, at) => <StepLine key={step.id ?? at} step={step} live={live} grouped />)}</ol>
    </details>}
    {notes.length > 0 && <ol role="list">{notes.map((note, at) => <StepLine key={at} step={note} live={live} grouped />)}</ol>}
  </>;
}

/** What JüNA does: open while it works, one closed line once the answer starts. A specialist's steps are folded under the step that asked it. */
function Activity({ turn }: { turn: Turn }) {
  const live = isLive(turn);
  const working = live && turn.busy;
  const [open, setOpen] = useState(working);
  useEffect(() => setOpen(working), [working]);
  const count = turn.steps.filter(step => step.state !== 'note').length;
  if (!working && !turn.steps.length) return null;
  return <details className="activity" open={open} onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>
      {working ? ICONS.running : <ChevronRight className="chevron" aria-hidden />}
      <span className="activity-label">{working
        ? (turn.state === 'stopping' ? ['Stopping…'] : workingLines(turn)).map((line, index) => <span key={index}><ShortText text={line} /></span>)
        : `Worked for ${duration(turn.seconds)}`}</span>
      <span className="activity-time">{working ? duration(turn.seconds) : `${count} ${count === 1 ? 'step' : 'steps'}`}</span>
    </summary>
    {/* Safari drops the list's meaning from a list styled as a grid; the role gives it back. */}
    {turn.steps.length > 0 && <ol role="list">{stepGroups(turn.steps).map(({ step, inside }, index) =>
      <StepLine key={step.id ?? index} step={step} live={live}>
        {inside.length > 0 && <SpecialistSteps inside={inside} live={live} />}
      </StepLine>)}</ol>}
  </details>;
}

function FileButton({ file }: { file: Artifact }) {
  return <a className="button small" href={artifactAddress(file.artifact_id)} download={file.filename}><Download aria-hidden />{file.filename}</a>;
}

/** Plots first, then files. Files that belong together, or several at once, share one closed line. */
function Artifacts({ items }: { items: Artifact[] }) {
  const images = items.filter(item => item.kind === 'image' && !item.group_id && item.category !== 'record');
  const others = items.filter(item => !images.includes(item));
  const alone = others.filter(item => !item.group_id && item.category !== 'record').length === 1;
  const groups = Object.entries(Object.groupBy(others, item =>
    item.category === 'record' ? 'Execution details' : item.group_id ? item.group_label || 'Files' : alone ? '' : 'Generated files')) as [string, Artifact[]][];
  return <>
    {images.map(item => <Plot key={item.artifact_id} item={item} />)}
    {groups.map(([name, files]) => name
      ? <details key={name} className="file-group">
          <summary><ChevronRight className="chevron" aria-hidden />{name} ({files.length} {files.length === 1 ? 'file' : 'files'})</summary>
          <div className="row">{files.map(file => file.kind === 'image' ? <Plot key={file.artifact_id} item={file} /> : <FileButton key={file.artifact_id} file={file} />)}</div>
        </details>
      : <div key={name} className="row"><FileButton file={files[0]} /></div>)}
  </>;
}

function Plot({ item }: { item: Artifact }) {
  return <figure>
    <img src={artifactAddress(item.artifact_id)} alt={item.caption || item.filename} width={item.width ?? undefined} height={item.height ?? undefined} loading="lazy" />
    <figcaption>{item.caption}<FileButton file={item} /></figcaption>
  </figure>;
}

function QuestionCard({ ask, onAnswer }: { ask: Question; onAnswer: (text: string) => void }) {
  const [text, setText] = useState('');
  return <form className="question" onSubmit={event => { event.preventDefault(); if (text.trim()) onAnswer(text.trim()); }}>
    <h3><MessageCircleQuestion aria-hidden />JüNA needs your answer</h3>
    <p><WithFormulas text={ask.question} /></p>
    {ask.options.length > 0 && <div className="row">{ask.options.map(option => <button key={option} type="button" className="button" onClick={() => onAnswer(option)}>{option}</button>)}</div>}
    <div className="row">
      <label className="hidden" htmlFor="own-answer">Answer in your own words</label>
      <input id="own-answer" value={text} maxLength={10_000} placeholder={ask.options.length ? 'Or answer in your own words' : 'Your answer'} onChange={event => setText(event.target.value)} />
      <button type="submit" className="button primary" disabled={!text.trim()}>Answer</button>
    </div>
  </form>;
}

type Actions = {
  onAnswer: (ask: Question, text: string) => void;
  onRetry: () => void;
  /** Puts a correction that came too late into the message box. */
  onReuse: (text: string) => void;
};

function TurnView({ turn, onAnswer, onRetry, onReuse }: { turn: Turn } & Actions) {
  // Lets typing and clicking go first when a long answer arrives quickly.
  const answer = useDeferredValue(answerOf(turn));
  return <article className="turn">
    {turn.question && <div className="asked">
      <h2 className="hidden">You asked</h2>
      <p><WithFormulas text={turn.question} /></p>
      {turn.files.length > 0 && <ul className="chips" aria-label="Attached files">{turn.files.map(({ name }) => <li key={name} className="chip"><FileText aria-hidden />{name}</li>)}</ul>}
    </div>}
    <Activity turn={turn} />
    {turn.guidance.map(item => <div key={item.id} className="guidance">
      <p><strong>{GUIDANCE[item.status]}</strong> {item.text}</p>
      {item.status === 'not_applied' && <button type="button" className="button small" onClick={() => onReuse(item.text)}>Use as next message</button>}
    </div>)}
    {turn.answered.map((item, index) => <div key={index} className="answered">
      <h2 className="hidden">JüNA asked</h2>
      <p><MessageCircleQuestion aria-hidden /><span><WithFormulas text={item.question} /></span></p>
      <div className="asked">
        <h2 className="hidden">You answered</h2>
        <p><WithFormulas text={item.answer} /></p>
      </div>
    </div>)}
    {answer && <div className="answer">
      <h2 className="hidden">JüNA answered</h2>
      <RichText text={answer} stillWriting={isLive(turn)} />
    </div>}
    {turn.unchecked && answer && !isLive(turn) && <p className="note caution"><TriangleAlert aria-hidden />Not checked on the web. Verify values and papers before you use them.</p>}
    <Artifacts items={turn.artifacts} />
    {turn.state === 'cancelled' && <p className="note">{answer ? 'Stopped. This answer is not complete.' : 'You stopped this answer.'}</p>}
    {turn.error && <div className="problem" role="alert"><TriangleAlert aria-hidden /><p>{turn.error}</p>
      {turn.state === 'failed' && turn.question && <button type="button" className="button" onClick={onRetry}><RotateCcw aria-hidden />Try again</button>}
    </div>}
    {turn.ask && !isLive(turn) && <QuestionCard key={turn.ask.interrupt_id} ask={turn.ask} onAnswer={text => onAnswer(turn.ask!, text)} />}
  </article>;
}

/** What a screen reader is told. Announcing every word of the answer would be noise. */
function announcement(turn?: Turn) {
  if (!turn) return '';
  if (isLive(turn)) return 'JüNA is working.';
  if (turn.ask) return 'JüNA needs your answer.';
  return turn.state === 'completed' ? 'The answer is ready.' : '';
}

/** One conversation. `children` stays below it: the message box. */
export function Thread({ turns, children, ...actions }: { turns: Turn[]; children: ReactNode } & Actions) {
  const scroller = useRef<HTMLDivElement>(null);
  const end = useRef<HTMLDivElement>(null);
  const [atEnd, setAtEnd] = useState(true);
  // Newer browsers return a promise from scrollTo. React would take it for clean-up code, so it is not passed on.
  const toEnd = (behavior: ScrollBehavior) => { scroller.current!.scrollTo({ top: scroller.current!.scrollHeight, behavior }); };

  useEffect(() => {
    const observer = new IntersectionObserver(entries => setAtEnd(entries.at(-1)!.isIntersecting), { root: scroller.current, rootMargin: '0px 0px 80px' });
    observer.observe(end.current!);
    return () => observer.disconnect();
  }, []);
  // Follow the answer only while the reader is at the end, never pull them back.
  useEffect(() => { if (atEnd) toEnd('instant'); }, [turns]);
  // A new question is always shown, wherever the reader was.
  useEffect(() => toEnd('instant'), [turns.length]);

  return <>
    <div ref={scroller} className="thread">
      <div className="column">
        {turns.map(turn => <TurnView key={turn.id} turn={turn} {...actions} />)}
        <div ref={end} className="thread-end" />
      </div>
    </div>
    <div className="dock column">
      {!atEnd && <button type="button" className="button jump" onClick={() => toEnd('auto')}><ArrowDown aria-hidden />Latest</button>}
      {children}
    </div>
    <p className="hidden" role="status">{announcement(turns.at(-1))}</p>
  </>;
}
