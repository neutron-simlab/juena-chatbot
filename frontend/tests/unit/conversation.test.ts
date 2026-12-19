// The events come from the real server code, recorded by tests/test_page_events.py.

import { expect, test } from 'vitest';
import { answerOf, conversation, CONNECTION_LOST, foldLabel, isLive, stepGroups, turnsFrom, workingLines, type Action, type Turn } from '../../src/conversation';
import { readEvents, type Artifact, type Message, type StreamEvent } from '../../src/events';
import recorded from './recorded-events.json';

const { question, stop, plot, failure, specialists } = recorded as unknown as Record<'question' | 'stop' | 'plot' | 'failure' | 'specialists', {
  events: StreamEvent[]; resumed: StreamEvent[]; stored: Message[];
}>;
const ask = (text: string): Action => ({ type: 'send', text, files: [], at: 0 });
const play = (turns: Turn[], ...actions: Action[]) => actions.reduce(conversation, turns);
const steps = (turn: Turn) => turn.steps.map(step => `${step.state}: ${step.label}`);

test('an answer pauses for a question and continues in the same turn', () => {
  const paused = play([], ask('Please ask about fixture scope'), ...question.events).at(-1)!;
  expect(paused).toMatchObject({ state: 'paused', ask: { question: 'Which fixture scope?', options: ['FAIR', 'NeXus'] } });
  expect(paused.guidance).toMatchObject([{ text: 'Use only the NeXus evidence', status: 'applied' }]);

  const turns = play([paused], { type: 'answer', text: 'FAIR', at: 0 }, ...question.resumed);
  expect(turns).toHaveLength(1);
  expect(turns[0]).toMatchObject({ state: 'completed', ask: undefined, error: undefined, writing: '' });
  expect(turns[0].answered).toEqual([{ question: 'Which fixture scope?', answer: 'FAIR' }]);
  expect(answerOf(turns[0])).toBe('Fixture answer: Use only the NeXus evidence');
  expect(turns[0].guidance).toHaveLength(1); // the resumed run reports none, the earlier one stays
  expect(steps(turns[0])).toEqual([
    'done: search(1)', 'done: Question for you: “Which fixture scope?”',
  ]);
});

test('after a reload, answering a question adds no step named after a tool', () => {
  const paused = play([], ask('Please ask about fixture scope'), ...question.events).at(-1)!;
  const reloaded = { ...paused, steps: [] }; // steps are not stored
  const turn = play([reloaded], { type: 'answer', text: 'FAIR', at: 0 }, ...question.resumed)[0];
  expect(steps(turn)).toEqual([]);
});

test('the answer appears word by word', () => {
  const words = question.resumed.filter(event => event.type === 'token').slice(0, 3);
  const turn = play([], ask('…'), ...question.resumed.slice(0, 4), ...words)[0];
  expect(answerOf(turn)).toBe('Fixture answer: Use ');
  expect(turn.busy).toBe(false);
  expect(isLive(turn)).toBe(true);
});

test('text written before a tool is used stays above the rest of the answer', () => {
  const message = (id: string, content: string): StreamEvent => ({ type: 'message', content: { type: 'ai', id, content, custom_data: {} } });
  const turn = play([], ask('…'), { type: 'token', content: 'Let me ' }, message('1', 'Let me look.'),
    { type: 'status', phase: 'tool_call', label: 'Search', tool_call_id: 'a' }, message('2', 'Found it.'), message('2', 'Found it!'))[0];
  expect(answerOf(turn)).toBe('Let me look.\n\nFound it!');
});

test('an unchecked answer is marked, live and after a reload', () => {
  const message: Message = { type: 'ai', id: '1', content: 'Down.', custom_data: {}, response_metadata: { unchecked: true } };
  expect(play([], ask('…'), { type: 'message', content: message })[0].unchecked).toBe(true);
  expect(turnsFrom([{ type: 'human', id: '0', content: '…', custom_data: {} }, message])[0].unchecked).toBe(true);
  expect(play([], ask('…'), { type: 'message', content: { ...message, response_metadata: {} } })[0].unchecked).toBeFalsy();
});

test('two specialists at once: each step is listed under the specialist that took it', () => {
  const turn = play([], ask('Ask two specialists'), ...specialists.events)[0];
  expect(stepGroups(turn.steps).map(({ step, inside }) => [`${step.state}: ${step.label}`, inside.map(child => `${child.state}: ${child.agent}`)])).toEqual([
    ['done: Ask the neutron research specialist: “papers”', ['done: neutron-research-specialist']],
    ['done: Ask the software specialist: “fit”', ['failed: software-specialist', 'done: software-specialist']],
  ]);
});

test('each specialist folds into one line that counts its steps and its failures', () => {
  const turn = play([], ask('Ask two specialists'), ...specialists.events)[0];
  expect(stepGroups(turn.steps).map(({ inside }) => foldLabel(inside))).toEqual(['1 step', '2 steps, 1 failed']);
});

test('the closed list names each specialist at work, and only while more than one works', () => {
  const until = (phase: string, id: string) => play([], ask('…'), ...specialists.events.slice(0, 1 + specialists.events.findIndex(event =>
    event.type === 'status' && event.phase === phase && event.tool_call_id === id)))[0];
  expect(workingLines(until('tool_call', 'fixture-fit'))).toEqual(['Neutron research specialist: search(1)', 'Software specialist: search(1)']);
  const one = until('tool', 'fixture-neutron'); // the neutron specialist is done
  expect(workingLines(one)).toEqual([one.label]);
});

test('a stopped answer is not an error', () => {
  const turn = play([], ask('…'), ...stop.events)[0];
  expect(turn).toMatchObject({ state: 'cancelled', error: undefined });
  expect(turnsFrom(stop.stored)[0]).toMatchObject({ state: 'cancelled', texts: [] });
});

test('a failed answer shows the first, more precise reason', () => {
  expect(play([], ask('…'), ...failure.events)[0]).toMatchObject({ state: 'failed', error: 'Internal server error' });
});

test('a broken connection is noticed, a finished answer is left alone', () => {
  const cut = play([], ask('…'), ...plot.events.slice(0, 5), { type: 'closed' })[0];
  expect(cut).toMatchObject({ state: 'failed', error: CONNECTION_LOST });
  const finished = play([], ask('…'), ...plot.events);
  expect(play(finished, { type: 'closed' })).toEqual(finished);
});

test('a plot is shown once, live and after a reload', () => {
  const live = play([], ask('Make a plot'), ...plot.events)[0];
  const loaded = turnsFrom(plot.stored)[0];
  for (const turn of [live, loaded]) {
    expect(turn.artifacts).toMatchObject([{ filename: 'fit.png', kind: 'image', width: 4, height: 3 }]);
    expect(answerOf(turn)).toBe('Fixture answer: original scope');
  }
  expect(loaded.artifacts[0].artifact_id).toBe(live.artifacts[0].artifact_id);
});

test('a file written again replaces its earlier version', () => {
  // As the sandbox names them: a corrected file gets a new path and keeps its own name.
  const files = ([
    ['1', 'analysis.py', '/workspace/outputs/analysis.py'], ['2', 'result.csv', '/workspace/outputs/result.csv'],
    ['3', 'analysis.py', '/workspace/outputs/analysis-7113d94653be.py'], ['4', 'analysis.py', null],
    ['5', 'analysis.py', '/workspace/outputs/analysis-a527b18daac5.py'], ['6', 'analysis.py', '/workspace/outputs/second/analysis.py'],
  ] as const).map(([artifact_id, filename, workspace_path]): Artifact => ({ artifact_id, filename, workspace_path, kind: 'file' }));
  const newest = ['2', '4', '5', '6'];
  const live = play([], ask('…'), ...files.map((file): StreamEvent => ({ type: 'artifact', ...file })))[0];
  expect(live.artifacts.map(item => item.artifact_id)).toEqual(newest);
  const [loaded] = turnsFrom([{ type: 'ai', content: 'Done.', custom_data: { artifacts: files } }] as Message[]);
  expect(loaded.artifacts.map(item => item.artifact_id)).toEqual(newest);
});

test('a stored conversation looks like the live one', () => {
  expect(turnsFrom(question.stored)).toMatchObject([{
    question: 'Please ask about fixture scope', state: 'completed',
    texts: [{ text: 'Fixture answer: Use only the NeXus evidence' }],
    guidance: [{ text: 'Use only the NeXus evidence', status: 'applied' }],
    answered: [{ question: 'Which fixture scope?', answer: 'FAIR' }],
  }]);
});

test('the time spent waiting for the user does not count', () => {
  const paused = play([], { type: 'send', text: '…', files: [], at: 1_000 }, { type: 'second', at: 6_000 }, ...question.events);
  const turn = play(paused, { type: 'answer', text: 'FAIR', at: 60_000 }, { type: 'second', at: 62_000 })[0];
  expect(turn.seconds).toBe(7);
});

test('events survive being cut anywhere by the network', async () => {
  const bytes = new TextEncoder().encode(': ping\r\n\r\n' + question.events.map(event => `data: ${JSON.stringify(event)}\r\n\r\n`).join(''));
  for (const size of [1, 7, 4096]) {
    const body = new ReadableStream<Uint8Array>({
      start(stream) {
        for (let at = 0; at < bytes.length; at += size) stream.enqueue(bytes.slice(at, at + size));
        stream.close();
      },
    });
    expect(await Array.fromAsync(readEvents(body))).toEqual(question.events);
  }
});
