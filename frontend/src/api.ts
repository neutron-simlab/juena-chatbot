// The calls to the JüNA API. The page and the API share one address, so the
// browser sends the sign-in cookie along by itself.

import type { Message, Question } from './events';

export type Uploads = {
  text_suffixes: string[]; binary_suffixes: string[];
  max_files: number; max_text_bytes: number; max_binary_bytes: number; max_total_bytes: number;
};
export type Option = { id: string; name: string };

/** The answer of `/ui-config` (src/juena/server/page.py). */
export type Config = {
  development_sign_in: boolean;
  streamlit_url: string;
  models: Option[]; default_model: string;
  levels: Option[]; default_level: string;
  starters: { label: string; prompt: string }[];
  max_message_chars: number;
  uploads: Uploads;
};
/** `chat_ready`: a Blablador key is saved, so questions can be answered. */
export type User = { email: string | null; display_name: string | null; chat_ready: boolean };
export type Chat = { thread_id: string; title: string; updated_at: string };
/** What the user picked below the message box. */
export type Settings = { model: string; level: string };
export type Research = { running: number; ready: number };

/** The API answered, but it refused or failed. */
export class ApiError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}
export const isSignedOut = (error: unknown) => error instanceof ApiError && error.status === 401;
/** What to tell the user when a request did not work. */
export const reasonFor = (error: unknown) => error instanceof ApiError ? error.message : 'JüNA cannot be reached. Please try again.';

async function request(path: string, method: string, body?: object, signal?: AbortSignal): Promise<Response> {
  const response = await fetch(path, {
    method, signal,
    ...(body instanceof FormData ? { body } : body && { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  });
  if (response.ok) return response;
  // The API explains itself in `detail`: a sentence, or an object that holds one.
  // A gateway in front of it may answer with something else entirely.
  const detail = await response.json().then(answer => answer.detail, () => null);
  const reason = typeof detail === 'string' ? detail : detail?.message;
  throw new ApiError(response.status, reason ?? `JüNA answered with error ${response.status}.`);
}
const call = async <T>(path: string, method = 'GET', body?: object): Promise<T> => (await request(path, method, body)).json();

const AGENT = 'juena';
const PROVIDER = 'blablador';
const part = encodeURIComponent;

export const getConfig = () => call<Config>('/ui-config');
export const getUser = () => call<User>('/auth/me');
/** The newest conversations first; 100 is the most the API sends at once. */
export const getChats = () => call<Chat[]>('/chats?limit=100');
export const renameChat = (id: string, title: string) => call(`/chats/${part(id)}`, 'PATCH', { title });
export const deleteChat = (id: string) => call(`/threads/${part(id)}`, 'DELETE');
export const getMessages = (id: string) => call<{ messages: Message[] }>(`/chats/${part(id)}`).then(chat => chat.messages);
export const getResearch = (id: string) => call<Research>(`/research?thread_id=${part(id)}`);
export const artifactAddress = (id: string) => `/artifacts/${part(id)}`;

/** The question or approval this conversation still waits for. */
export const getPending = (id: string, { model }: Settings) =>
  call<{ clarification: Question | null; approval: object | null }>(
    `/threads/${part(id)}/pending-interrupt?${new URLSearchParams({ agent_id: AGENT, provider: PROVIDER, model })}`);

/** Sends a message. The answer stays open and carries one event after the other. */
export async function sendMessage(thread_id: string, message: string, files: File[], settings: Settings, signal: AbortSignal) {
  const fields = { message, thread_id, provider: PROVIDER, ...settings };
  if (!files.length) return (await request(`/${AGENT}/stream`, 'POST', fields, signal)).body!;
  const form = new FormData();
  for (const [name, value] of Object.entries(fields)) form.append(name, value);
  for (const file of files) form.append('attachments', file);
  return (await request(`/${AGENT}/stream_with_files`, 'POST', form, signal)).body!;
}

/** Answers JüNA's question. The rest of its answer arrives as in `sendMessage`. */
export async function sendAnswer(thread_id: string, interrupt_id: string, answer: string, { model }: Settings, signal: AbortSignal) {
  const body = { thread_id, interrupt_id, kind: 'clarification', provider: PROVIDER, model, answer };
  return (await request(`/${AGENT}/resume`, 'POST', body, signal)).body!;
}

export const stopRun = (thread: string, run: string) => call(`/threads/${part(thread)}/runs/${part(run)}/stop`, 'POST');
/** The same id sent twice counts once, so a correction can be sent again when its confirmation got lost. */
export const guideRun = (thread: string, run: string, instruction_id: string, text: string) =>
  call(`/threads/${part(thread)}/runs/${part(run)}/steer`, 'POST', { instruction_id, text });
