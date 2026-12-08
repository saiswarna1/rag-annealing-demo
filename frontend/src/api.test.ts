import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, SseParser, ask, errorMessage } from "./api";
import type { AskEvent } from "./types";

const block = (name: string, data: unknown) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;

describe("SseParser", () => {
  it("handles events split anywhere, even inside a line", () => {
    const text = block("token", { panel: "top_k", text: "Hel" }) + block("token", { panel: "annealing", text: "lo" });
    for (let cut = 1; cut < text.length; cut++) {
      const p = new SseParser();
      const events = [...p.push(text.slice(0, cut)), ...p.push(text.slice(cut)), ...p.flush()];
      expect(events.map((e) => e.data)).toEqual([{ panel: "top_k", text: "Hel" }, { panel: "annealing", text: "lo" }]);
    }
  });

  it("accepts Windows line endings, a missing last blank line, and ignores unknown events", () => {
    const p = new SseParser();
    const events = [
      ...p.push('event: ping\r\ndata: {}\r\n\r\nevent: end\r\ndata: {"llm_ms": 5, "ran_in_parallel": true}'),
      ...p.flush(),
    ];
    expect(events).toEqual([{ event: "end", data: { llm_ms: 5, ran_in_parallel: true } }]);
  });

  it("joins multi-line data", () => {
    expect(new SseParser().push('event: error\ndata: {"panel": "top_k",\ndata: "message": "x"}\n\n')).toEqual([
      { event: "error", data: { panel: "top_k", message: "x" } },
    ]);
  });
});

function streamOf(parts: string[]): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder();
  return new ReadableStream({
    start(c) {
      parts.forEach((p) => c.enqueue(bytes.encode(p)));
      c.close();
    },
  });
}

describe("ask", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("posts the question and passes every event on", async () => {
    const text = block("token", { panel: "top_k", text: "é" }) + block("end", { llm_ms: 1, ran_in_parallel: true });
    const bytes = new TextEncoder().encode(text);
    // split inside the two-byte "é" to check the decoder keeps it whole
    const at = text.indexOf("é") + 1;
    const fetchMock = vi.fn(async () =>
      new Response(new ReadableStream({ start(c) { c.enqueue(bytes.slice(0, at)); c.enqueue(bytes.slice(at)); c.close(); } }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const events: AskEvent[] = [];
    await ask("q?", new AbortController().signal, (e) => events.push(e));
    expect(events.map((e) => e.event)).toEqual(["token", "end"]);
    expect(events[0].data).toEqual({ panel: "top_k", text: "é" });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/ask");
    expect(JSON.parse(init.body as string)).toEqual({ question: "q?" });
  });

  it("turns error answers into readable messages", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ message: "no documents are loaded yet" }, { status: 409 })));
    await expect(ask("q", new AbortController().signal, () => {})).rejects.toThrow("no documents are loaded yet");
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    await expect(ask("q", new AbortController().signal, () => {})).rejects.toBeInstanceOf(ApiError);
  });

  it("explains 422 and a stopped backend", async () => {
    expect(await errorMessage(Response.json({ detail: [] }, { status: 422 }))).toMatch("Please type a question");
    expect(await errorMessage(new Response("<html>Bad Gateway</html>", { status: 502 }))).toMatch("rag-backend");
  });

  it("works with a stream that arrives in one piece", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(streamOf([block("end", { llm_ms: 1, ran_in_parallel: null })]))));
    const events: AskEvent[] = [];
    await ask("q", new AbortController().signal, (e) => events.push(e));
    expect(events).toHaveLength(1);
  });
});
