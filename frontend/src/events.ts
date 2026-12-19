// What the JüNA API sends while an answer runs, and how to read it.

export type RunState = 'preparing' | 'running' | 'stopping' | 'finalizing' | 'completed' | 'paused' | 'cancelled' | 'failed';

/** A correction the user typed while an answer was running. */
export type Guidance = { id: string; text: string; status: 'received' | 'applied' | 'not_applied' };

export type Artifact = {
  artifact_id: string;
  filename: string;
  kind: 'image' | 'file';
  width?: number | null;
  height?: number | null;
  caption?: string;
  workspace_path?: string | null;
  /** "record": the commands JüNA ran, kept for checking. Everything else is a result. */
  category?: 'result' | 'record';
  group_id?: string | null;
  group_label?: string | null;
};

export type Question = { interrupt_id: string; question: string; options: string[] };

export type Message = {
  type: 'human' | 'ai' | 'tool' | 'custom' | 'system';
  id: string | null;
  content: string;
  custom_data: {
    attachments?: { name: string }[];
    steering?: { instruction_id: string; status: Guidance['status'] };
    answered_question?: { question: string };
    run_status?: string;
    artifacts?: Artifact[];
  };
  /** `unchecked`: the server found no web page or user file behind this answer. */
  response_metadata?: { unchecked?: boolean };
};

/** Sent with a step a specialist took: its name, and the supervisor's step that started it. */
export type FromSpecialist = { agent?: string; parent_tool_call_id?: string };

export type StreamEvent =
  | { type: 'thread'; thread_id: string }
  | { type: 'run'; run_id: string; state: RunState; error: string | null; instructions: Guidance[] }
  | ({
      type: 'status';
      phase: 'thinking' | 'researching' | 'tool_call' | 'tool' | 'done';
      label: string;
      tool_call_id?: string;
      failed?: boolean;
      from_subagent?: boolean;
    } & FromSpecialist)
  | ({ type: 'sandbox_status'; status: string; label?: string } & FromSpecialist)
  | { type: 'token'; content: string }
  | { type: 'message'; content: Message }
  | ({ type: 'artifact' } & Artifact)
  | ({ type: 'clarification_required' } & Question)
  | { type: 'approval_required' }
  | { type: 'error'; content: string };

/**
 * Yields each event as soon as it has arrived completely.
 *
 * The API keeps the answer to our request open and adds one line per event:
 * `data: {"type": …}`. The network cuts the text anywhere, also inside a line,
 * so an unfinished line waits for its rest. Lines that do not start with
 * `data:` are empty or only keep the connection awake.
 */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamEvent> {
  const decoder = new TextDecoder();
  const reader = body.getReader();
  let unfinished = '';
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    const lines = decoder.decode(part.value, { stream: true }).split('\n');
    lines[0] = unfinished + lines[0];
    unfinished = lines.pop()!;
    for (const line of lines) if (line.startsWith('data:')) yield JSON.parse(line.slice(5));
  }
}
