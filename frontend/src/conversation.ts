// Turns the API's events into what the page shows. One plain function without
// side effects: the same events always give the same screen, so it can be
// tested without a browser.

import type { Artifact, Guidance, Message, Question, RunState, StreamEvent } from './events';

/**
 * One line in the list of what JüNA did. A "note" is a remark, not a step.
 * A specialist's step names the specialist (`agent`) and the step that asked it (`parent`).
 */
export type Step = {
  id?: string; label: string; state: 'running' | 'done' | 'failed' | 'note'; nested: boolean; parent?: string; agent?: string;
};

/** One question and everything that came back for it. */
export type Turn = {
  id: string;
  question: string;
  /** Files sent with the question. A stored conversation only has their names. */
  files: (File | { name: string })[];
  state: RunState;
  /** Missing until the API has accepted the question. */
  runId?: string;
  /** JüNA is thinking or using a tool, not writing. */
  busy: boolean;
  label: string;
  steps: Step[];
  startedAt: number;
  seconds: number;
  /** Finished pieces of the answer. Usually one; more when JüNA wrote something before using a tool. */
  texts: { id: string | null; text: string }[];
  /** The piece being written right now. */
  writing: string;
  artifacts: Artifact[];
  guidance: Guidance[];
  /** Questions JüNA asked in between, and what the user said. */
  answered: { question: string; answer: string }[];
  /** JüNA waits for this answer. */
  ask?: Question;
  /** An old conversation waits for a command approval, which only the Streamlit page offers. */
  needsApproval?: boolean;
  /** The answer rests on the model's memory, so the page warns about it. */
  unchecked?: boolean;
  error?: string;
};

export type Action =
  | { type: 'load'; turns: Turn[] }
  | { type: 'send'; text: string; files: File[]; at: number }
  | { type: 'withdraw' }
  | { type: 'answer'; text: string; at: number }
  | { type: 'second'; at: number }
  | { type: 'stopped' }
  | { type: 'closed'; error?: string }
  | StreamEvent;

export const CONNECTION_LOST = 'The connection was lost before the answer was complete.';

const ENDED: RunState[] = ['completed', 'paused', 'cancelled', 'failed'];
export const isLive = (turn?: Turn) => !!turn && !ENDED.includes(turn.state);
export const answerOf = (turn: Turn) => [...turn.texts.map(piece => piece.text), turn.writing].filter(text => text.trim()).join('\n\n');

const newTurn = (question: string, files: Turn['files'], state: RunState, at = 0): Turn => ({
  id: crypto.randomUUID(), question, files, state, busy: true, label: 'Thinking…', steps: [],
  startedAt: at, seconds: 0, texts: [], writing: '', artifacts: [], guidance: [], answered: [],
});

export function conversation(turns: Turn[], action: Action): Turn[] {
  // What this page saw itself also has the steps, so it is only replaced when
  // the conversation went on somewhere else, for example in another tab.
  if (action.type === 'load') return action.turns.length > turns.length ? action.turns : turns;
  if (action.type === 'send') return [...turns, newTurn(action.text, action.files, 'preparing', action.at)];
  if (action.type === 'withdraw') return turns.slice(0, -1);
  const last = turns.at(-1);
  return last ? turns.with(-1, change(last, action)) : turns;
}

function change(turn: Turn, action: Exclude<Action, { type: 'load' | 'send' | 'withdraw' }>): Turn {
  switch (action.type) {
    case 'second':
      return { ...turn, seconds: Math.round((action.at - turn.startedAt) / 1000) };
    case 'answer':
      return {
        ...turn, ask: undefined, error: undefined, runId: undefined, state: 'preparing', busy: true, label: 'Continuing…',
        startedAt: action.at - turn.seconds * 1000, // the time JüNA waited for the user does not count
        answered: turn.ask ? [...turn.answered, { question: turn.ask.question, answer: action.text }] : turn.answered,
      };
    case 'stopped':
      return { ...turn, state: 'cancelled' };
    case 'closed': // the API always reports an end state first, so without one the connection broke
      return isLive(turn) ? { ...turn, state: 'failed', error: action.error ?? turn.error ?? CONNECTION_LOST } : turn;
    case 'thread':
      return turn;
    case 'run': {
      // An error sent before says more than the closing "The response failed".
      const others = turn.guidance.filter(old => !action.instructions.some(item => item.id === old.id));
      return { ...turn, runId: action.run_id, state: action.state, error: turn.error ?? action.error ?? undefined, guidance: [...others, ...action.instructions] };
    }
    case 'status':
      return changeSteps(turn, action);
    case 'sandbox_status':
      // Only a failed run needs a line of its own: it says why the step failed.
      return ['failed', 'timed_out'].includes(action.status)
        ? { ...turn, steps: [...turn.steps, { label: action.label ?? '', state: 'note', nested: true, parent: action.parent_tool_call_id, agent: action.agent }] }
        : { ...turn, label: action.label || turn.label };
    case 'token':
      return { ...turn, busy: false, writing: turn.writing + action.content };
    case 'message':
      return addMessage(turn, action.content);
    case 'artifact':
      return { ...turn, artifacts: addArtifacts(turn.artifacts, [action]) };
    case 'clarification_required':
      return { ...turn, ask: action, state: isLive(turn) ? turn.state : 'paused' };
    case 'approval_required':
      return { ...turn, needsApproval: true };
    case 'error':
      return { ...turn, error: action.content };
  }
}

function changeSteps(turn: Turn, { phase, label, tool_call_id: id, failed, from_subagent: nested = false, parent_tool_call_id: parent, agent }: Extract<StreamEvent, { type: 'status' }>): Turn {
  if (phase === 'done') return { ...turn, busy: false };
  const known = turn.steps.some(step => step.id && step.id === id);
  const update = (change: Partial<Step>) => known
    ? turn.steps.map(step => step.id === id ? { ...step, ...change } : step)
    : [...turn.steps, { id, label, nested, parent, agent, state: 'running' as const, ...change }];
  // After an answered question the API repeats steps already shown; they keep their place.
  if (phase === 'tool_call') return { ...turn, busy: true, label, steps: update({ label }) };
  // A step that ends without having started here could only show "Ran ask_user". This happens
  // after a reload while JüNA waits for an answer.
  if (phase === 'tool' && !known) return turn;
  if (phase === 'tool') return { ...turn, steps: update({ state: failed ? 'failed' : 'done' }) };
  return { ...turn, busy: true, label: label || turn.label };
}

/** A step, and the steps of the specialist it asked, if any. */
export type StepGroup = { step: Step; inside: Step[] };

/**
 * Lists each specialist's steps under the step that asked it, so specialists working
 * at the same time do not mix. A step whose asking step is not shown stays in the list.
 */
export function stepGroups(steps: Step[]): StepGroup[] {
  const asking = new Set(steps.map(step => step.id));
  const shown = (step: Step) => !!step.parent && asking.has(step.parent);
  const inside = Map.groupBy(steps.filter(shown), step => step.parent);
  return steps.filter(step => !shown(step)).map(step => ({ step, inside: (step.id && inside.get(step.id)) || [] }));
}

/** How a specialist's folded steps are counted, such as "9 steps, 1 failed". */
export function foldLabel(steps: Step[]): string {
  const failed = steps.filter(step => step.state === 'failed').length;
  return `${steps.length} ${steps.length === 1 ? 'step' : 'steps'}${failed ? `, ${failed} failed` : ''}`;
}

/** "neutron-research-specialist" reads "Neutron research specialist". */
const readable = (name: string) => name.charAt(0).toUpperCase() + name.slice(1).replaceAll(/[-_]+/g, ' ');

/**
 * The panel's heading while JüNA works, which stays in view when the panel is closed. When
 * several specialists work at once, one line each with its latest step; otherwise the latest thing JüNA did.
 */
export function workingLines(turn: Turn): string[] {
  const working = stepGroups(turn.steps).filter(({ step, inside }) => step.state === 'running' && inside.length);
  if (working.length < 2) return [turn.label];
  return working.map(({ inside }) => {
    const latest = inside.at(-1)!;
    return latest.agent ? `${readable(latest.agent)}: ${latest.label}` : latest.label;
  });
}

/** A complete message replaces the words received one by one. */
function addMessage(turn: Turn, message: Message): Turn {
  if (message.type !== 'ai') return turn; // the question and the guidance are on the page already
  const piece = { id: message.id, text: message.content };
  const at = message.id ? turn.texts.findIndex(text => text.id === message.id) : -1;
  return {
    ...turn, busy: false, writing: '',
    texts: at < 0 ? [...turn.texts, piece] : turn.texts.with(at, piece),
    artifacts: addArtifacts(turn.artifacts, message.custom_data.artifacts ?? []),
    unchecked: turn.unchecked || message.response_metadata?.unchecked,
  };
}

/** The folder and own name of a file. The sandbox saves a corrected file under a new path, `analysis-7113d9.py`, and keeps its name. */
const place = ({ workspace_path: path, filename, category }: Artifact) =>
  path && category !== 'record' && path.slice(0, path.lastIndexOf('/') + 1) + filename;

/** A file written again replaces its earlier version instead of showing twice. */
function addArtifacts(held: Artifact[], added: Artifact[]) {
  return added.reduce((files, item) =>
    [...files.filter(old => old.artifact_id !== item.artifact_id && (!place(item) || place(old) !== place(item))), item], held);
}

/** Rebuilds a conversation from the messages the API has stored. The steps are not stored. */
export function turnsFrom(messages: Message[]): Turn[] {
  const turns: Turn[] = [];
  for (const message of messages) {
    const { attachments = [], steering, answered_question, run_status } = message.custom_data;
    if (message.type === 'human' && !steering && !answered_question) {
      turns.push({ ...newTurn(message.content, attachments, 'completed'), busy: false });
      continue;
    }
    if (message.type !== 'human' && message.type !== 'ai') continue;
    let turn = turns.pop() ?? { ...newTurn('', [], 'completed'), busy: false };
    if (steering) {
      turn = { ...turn, guidance: [...turn.guidance, { id: steering.instruction_id, text: message.content, status: steering.status }] };
    } else if (answered_question) {
      turn = { ...turn, answered: [...turn.answered, { question: answered_question.question, answer: message.content }] };
    } else if (message.id?.startsWith('stopped:')) { // the API's own closing line, not part of the answer
      turn = run_status === 'failed' ? { ...turn, state: 'failed', error: message.content } : { ...turn, state: 'cancelled' };
    } else {
      turn = addMessage(turn, message);
      if (run_status === 'cancelled') turn = { ...turn, state: 'cancelled' };
    }
    turns.push(turn);
  }
  return turns;
}
