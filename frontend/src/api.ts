// Talking to the backend: health, and the streamed answers of POST /api/ask.
import type { AskEvent, Health } from "./types";

export class ApiError extends Error {}

const KNOWN_EVENTS = new Set(["retrieval", "thinking", "token", "done", "error", "end"]);

/** Splits a server-sent event stream into events. Network reads can end anywhere,
 *  even inside a line, so incomplete text is kept until the rest arrives. */
export class SseParser {
  private buffer = "";

  push(text: string): AskEvent[] {
    this.buffer += text.replace(/\r\n?/g, "\n");
    const blocks = this.buffer.split("\n\n");
    this.buffer = blocks.pop() ?? "";
    return blocks.flatMap((block) => parseBlock(block));
  }

  /** Whatever is left when the stream ends (a last event without the closing blank line). */
  flush(): AskEvent[] {
    const rest = this.buffer;
    this.buffer = "";
    return rest.trim() ? parseBlock(rest) : [];
  }
}

function parseBlock(block: string): AskEvent[] {
  let name = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) name = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (!data.length || !KNOWN_EVENTS.has(name)) return [];
  return [{ event: name, data: JSON.parse(data.join("\n")) } as AskEvent];
}

/** Ask a question; `onEvent` gets every event as it arrives. Resolves when the stream ends.
 *  Abort `signal` to stop (the backend then stops writing the answers). */
export async function ask(question: string, signal: AbortSignal, onEvent: (e: AskEvent) => void): Promise<void> {
  let response: Response;
  try {
    response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch (err) {
    if (signal.aborted) throw err;
    throw new ApiError("Cannot reach the app. Is it running? (docker compose up -d)");
  }
  if (!response.ok) throw new ApiError(await errorMessage(response));
  if (!response.body) throw new ApiError("The browser did not receive the answer stream.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parser.push(decoder.decode(value, { stream: true })).forEach(onEvent);
  }
  parser.push(decoder.decode()).forEach(onEvent);
  parser.flush().forEach(onEvent);
}

export async function errorMessage(response: Response): Promise<string> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    /* not JSON, e.g. nginx's page when the backend is down */
  }
  const message = (body as { message?: unknown } | null)?.message;
  if (typeof message === "string") return message;
  if (response.status === 422) return "Please type a question (at most 2000 characters).";
  if (response.status === 502 || response.status === 504)
    return "The backend is not answering. Is the rag-backend container running? (docker compose up -d)";
  return `The backend answered with an error (HTTP ${response.status}).`;
}

export async function getHealth(): Promise<Health> {
  const response = await fetch("/api/health");
  if (response.status !== 200 && response.status !== 503) throw new ApiError(await errorMessage(response));
  return (await response.json()) as Health;
}
