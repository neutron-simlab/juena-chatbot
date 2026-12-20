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
  /** JüNA's official address. Signing in works only there. */
  public_url: string;
  streamlit_url: string;
  models: Option[]; default_model: string;
  levels: Option[]; default_level: string;
  starters: { label: string; prompt: string }[];
  max_message_chars: number;
  uploads: Uploads;
  /** Code runs in a sandbox, so a file named with @ in a message is given to the analysis. */
  analysis: boolean;
};
export type Service = 'blablador' | 'tavily' | 'context7';
/**
 * `saved`: JüNA has a key. `available`: it can still be read; after a change of the
 * service's address it cannot. `endpoint` is sent back with every change of the key.
 */
export type KeyStatus = { saved: boolean; available: boolean; endpoint: string; validated_at: string | null };
export type Keys = Record<Service, KeyStatus>;
/** `chat_ready`: a Blablador key is saved, so questions can be answered. `is_admin`: may open the administration page. */
export type User = { email: string | null; display_name: string | null; chat_ready: boolean; is_admin: boolean; credentials: Keys; evaluation: Evaluation };
/** Whether the user includes their chats in JüNA's evaluations. Not `available` on a server that records nothing. */
export type Evaluation = { available: boolean; sharing: boolean; since: string | null };
export type Chat = { thread_id: string; title: string; updated_at: string };
/** What the user picked below the message box. */
export type Settings = { model: string; level: string };
export type Research = { running: number; ready: number };

/** The API answered, but it refused or failed. `code` names the reason, when the API gives one. */
export class ApiError extends Error {
  constructor(readonly status: number, message: string, readonly code = '') { super(message); }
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
  throw new ApiError(response.status, reason ?? `JüNA answered with error ${response.status}.`, detail?.code);
}
const call = async <T>(path: string, method = 'GET', body?: object, signal?: AbortSignal): Promise<T> => (await request(path, method, body, signal)).json();

const AGENT = 'juena';
const PROVIDER = 'blablador';
const part = encodeURIComponent;

export const getConfig = () => call<Config>('/ui-config');
export const getUser = () => call<User>('/auth/me');
/** Turning it off also deletes what was recorded so far. */
export const setSharing = (sharing: boolean) => call<Evaluation>('/auth/me/evaluation', 'PUT', { sharing });
/** The newest conversations first; 100 is the most the API sends at once. */
const KEYS = '/auth/me/credentials';
/** The service checks the key first. A key it refuses is not saved. */
export const saveKey = (service: Service, key: string, endpoint: string) => call<Keys>(`${KEYS}/${service}`, 'PUT', { key, endpoint });
export const removeKey = (service: Service, endpoint: string) => call<Keys>(`${KEYS}/${service}?${new URLSearchParams({ endpoint })}`, 'DELETE');
/** Blablador makes a key once the user approves it on Blablador's own page, which shows `user_code`. */
export type Approval = { user_code: string; approve_url: string };
export type ApprovalStatus = 'pending' | 'checking' | 'approved' | 'denied' | 'expired' | 'cancelled';
export const startApproval = () => call<Approval>(`${KEYS}/blablador/connect`, 'POST');
/** Also saves the key once it is approved. The key itself never reaches the page. */
export const pollApproval = (user_code: string, cancel = false) =>
  call<{ status: ApprovalStatus }>(`${KEYS}/blablador/connect/poll`, 'POST', { user_code, cancel }).then(answer => answer.status);

/** `alert_recipients`: addresses separated by commas, as the browser's email field writes them. */
export type MailSettings = {
  server: string; port: number; sender: string; alert_recipients: string; notify_new_users: boolean; notify_problems: boolean;
};
/** `configured`: the settings are saved, not only suggested. `user_count`: how many users an announcement reaches. */
export type Mail = MailSettings & { configured: boolean; user_count: number };
/** The addresses that got an email, and the ones that did not. */
export type Delivery = { sent: string[]; failed: string[] };
export const getMail = () => call<Mail>('/auth/admin/mail');
export const saveMail = (settings: MailSettings) => call<Mail>('/auth/admin/mail', 'PUT', settings);
export const sendTestMail = () => call<Delivery>('/auth/admin/mail/test', 'POST');
export const sendAnnouncement = (subject: string, text: string) => call<Delivery>('/auth/admin/announcement', 'POST', { subject, text });

export const getChats = () => call<Chat[]>('/chats?limit=100');
export const renameChat = (id: string, title: string) => call(`/chats/${part(id)}`, 'PATCH', { title });
/** Lets a fast model name a conversation. `named` is false while it has no topic yet, as after a greeting. */
export const nameChat = (id: string) => call<{ named: boolean }>(`/chats/${part(id)}/name`, 'POST');
export const deleteChat = (id: string) => call(`/threads/${part(id)}`, 'DELETE');
export const getMessages = (id: string) => call<{ messages: Message[] }>(`/chats/${part(id)}`).then(chat => chat.messages);
export const getResearch = (id: string) => call<Research>(`/research?thread_id=${part(id)}`);
export const artifactAddress = (id: string) => `/artifacts/${part(id)}`;

/** One file or folder. `writable`: inside /workspace, where the user and JüNA can change files. */
export type Entry = { path: string; is_dir: boolean; size: number; modified_at: string | null; writable: boolean };
/** One page of a folder, folders first. `next_offset` is null on the last page. */
export type Listing = { path: string; entries: Entry[]; next_offset: number | null };
/**
 * A file for the panel. `text` is empty when the file is not text, and only its start when
 * `truncated`. A save sends `revision` back: the file as it was when it was opened.
 */
export type FileView = {
  path: string; text: string; size: number; modified_at: string | null;
  writable: boolean; editable: boolean; is_text: boolean; truncated: boolean; revision: string | null;
};
const files = (thread: string) => `/threads/${part(thread)}/filesystem`;
/** Includes names that start with a dot, such as JüNA's own `/workspace/.scratch`. */
export const listFiles = (thread: string, path: string, offset = 0, signal?: AbortSignal) =>
  call<Listing>(`${files(thread)}?${new URLSearchParams({ path, offset: String(offset), hidden: 'true' })}`, 'GET', undefined, signal);
export const openFile = (thread: string, path: string) => call<FileView>(`${files(thread)}/file?${new URLSearchParams({ path })}`);
export const fileAddress = (thread: string, path: string) => `${files(thread)}/download?${new URLSearchParams({ path })}`;
/** Refused with 409 when the file changed since `revision`. */
export const saveFile = (thread: string, path: string, text: string, revision: string) =>
  call<{ path: string; revision: string }>(`${files(thread)}/file`, 'PUT', { path, text, revision });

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
