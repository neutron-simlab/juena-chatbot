// The conversations opened since the page was loaded, and their running answers.
//
// They are kept here and not in the part that draws one conversation. So an
// answer keeps arriving while the user reads or starts another conversation.

import { useEffect, useReducer, useRef } from 'react';
import { ApiError, getMessages, getPending, guideRun, isSignedOut, sendAnswer, sendMessage, stopRun, type Settings } from './api';
import { conversation, isLive, turnsFrom, type Action, type Turn } from './conversation';
import { readEvents, type Question, type RunState } from './events';

/**
 * A browser opens at most six connections to one address, and every running
 * answer holds one. Two stay free, so that Stop and opening a conversation
 * never have to wait for an answer to end.
 */
export const MOST_AT_ONCE = 4;

type All = Record<string, Turn[]>;
const change = (all: All, { thread, action }: { thread: string; action: Action }): All =>
  ({ ...all, [thread]: conversation(all[thread] ?? [], action) });

export function useConversations({ settings, onStarted, onEnded, onExpired }: {
  settings: Settings; onStarted: (thread: string) => void; onEnded: (thread: string) => void; onExpired: () => void;
}) {
  const [all, dispatch] = useReducer(change, {});
  const connections = useRef(new Map<string, AbortController>());
  const corrections = useRef(new Map<string, { id: string; text: string }>());
  // Answers arrive long after the function that asked for them was made. These
  // two always hold the newest values.
  const now = useRef({ all, onStarted, onEnded, onExpired });
  now.current = { all, onStarted, onEnded, onExpired };

  const last = (thread: string) => now.current.all[thread]?.at(-1);
  const tell = (thread: string, action: Action) => dispatch({ thread, action });
  const running = Object.keys(all).filter(thread => isLive(all[thread].at(-1)));

  const clock = running.join();
  useEffect(() => {
    if (!clock) return;
    const timer = setInterval(() => clock.split(',').forEach(thread => tell(thread, { type: 'second', at: Date.now() })), 1000);
    return () => clearInterval(timer);
  }, [clock]);

  // Closing the page stops its answers, so the browser asks the user first.
  useEffect(() => {
    if (!clock) return;
    const ask = (event: BeforeUnloadEvent) => event.preventDefault();
    addEventListener('beforeunload', ask);
    return () => removeEventListener('beforeunload', ask);
  }, [clock]);
  useEffect(() => () => connections.current.forEach(connection => connection.abort()), []);

  /** Shows the question or approval the API still waits for, if any. */
  const showPending = async (thread: string, unreachable?: Question) => {
    const pending = await getPending(thread, settings).catch(() => ({ clarification: unreachable, approval: null }));
    if (isLive(last(thread))) return;
    if (pending.clarification) tell(thread, { type: 'clarification_required', ...pending.clarification });
    if (pending.approval) tell(thread, { type: 'approval_required' });
  };

  /** Reads one answer from its first event to its end. */
  const follow = async (thread: string, start: (signal: AbortSignal) => Promise<ReadableStream<Uint8Array>>, answered?: Question) => {
    const connection = new AbortController();
    connections.current.set(thread, connection);
    let state: RunState | undefined;
    try {
      for await (const event of readEvents(await start(connection.signal))) {
        if (event.type === 'run') state = event.state;
        tell(thread, event);
        if (event.type === 'thread') now.current.onStarted(thread);
      }
      tell(thread, { type: 'closed' });
    } catch (error) {
      if (connection.signal.aborted) return tell(thread, { type: 'stopped' });
      if (isSignedOut(error)) return now.current.onExpired();
      tell(thread, { type: 'closed', error: error instanceof ApiError ? error.message : undefined });
    }
    now.current.onEnded(thread);
    // The question may still be open when its answer did not get through.
    if (answered && state !== 'completed' && state !== 'paused') await showPending(thread, answered);
  };

  return {
    all, running,

    /** Loads a conversation from the API. One whose answer is running is up to date already. */
    async open(thread: string) {
      if (isLive(last(thread))) return;
      tell(thread, { type: 'load', turns: turnsFrom(await getMessages(thread)) });
      await showPending(thread);
    },
    send(thread: string, text: string, files: File[]) {
      tell(thread, { type: 'send', text, files, at: Date.now() });
      void follow(thread, signal => sendMessage(thread, text, files, settings, signal));
    },
    /** Asks the last question again. */
    retry(thread: string) {
      const { question, files, runId } = last(thread)!;
      // Without a run the question never arrived. Its files have to be sent again too.
      if (!runId) tell(thread, { type: 'withdraw' });
      this.send(thread, question, runId ? [] : files.filter(file => file instanceof File));
    },
    answer(thread: string, ask: Question, text: string) {
      tell(thread, { type: 'answer', text, at: Date.now() });
      void follow(thread, signal => sendAnswer(thread, ask.interrupt_id, text, settings, signal), ask);
    },
    async stop(thread: string) {
      const run = last(thread)?.runId;
      if (run) await stopRun(thread, run);
      else connections.current.get(thread)?.abort(); // still sending the question
    },
    async guide(thread: string, text: string) {
      const held = corrections.current.get(thread);
      const correction = held?.text === text ? held : { id: crypto.randomUUID(), text };
      corrections.current.set(thread, correction);
      await guideRun(thread, last(thread)!.runId!, correction.id, text);
      corrections.current.delete(thread);
    },
  };
}
