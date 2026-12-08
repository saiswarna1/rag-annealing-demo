import { describe, expect, it } from "vitest";
import { initialState, reducer, type Action, type State } from "./state";
import type { Done, Retrieval } from "./types";

const retrieval = { question: "q" } as Retrieval;
const done = (panel: "top_k" | "annealing", answer: string) => ({ panel, answer, cited: [] }) as unknown as Done;
const run = (actions: Action[], from: State = initialState) => actions.reduce(reducer, from);
const start: Action[] = [{ type: "start", question: "q" }, { type: "event", event: { event: "retrieval", data: retrieval } }];

describe("page state", () => {
  it("builds each answer from its own pieces", () => {
    const s = run([
      ...start,
      { type: "event", event: { event: "token", data: { panel: "top_k", text: "Hel" } } },
      { type: "event", event: { event: "token", data: { panel: "annealing", text: "Other" } } },
      { type: "event", event: { event: "token", data: { panel: "top_k", text: "lo" } } },
    ]);
    expect(s.phase).toBe("answering");
    expect(s.panels.top_k.text).toBe("Hello");
    expect(s.panels.annealing.text).toBe("Other");
  });

  it("shows that the model is thinking until its answer starts", () => {
    const s = run([...start, { type: "event", event: { event: "thinking", data: { panel: "annealing" } } }]);
    expect(s.panels.annealing.thinking).toBe(true);
    expect(s.panels.top_k.thinking).toBeUndefined();
  });

  it("finishes normally", () => {
    const s = run([
      ...start,
      { type: "event", event: { event: "done", data: done("top_k", "A") } },
      { type: "event", event: { event: "error", data: { panel: "annealing", message: "boom" } } },
      { type: "event", event: { event: "end", data: { llm_ms: 1, ran_in_parallel: null } } },
      { type: "streamEnded" },
    ]);
    expect(s.phase).toBe("finished");
    expect(s.panels.top_k).toEqual({ text: "A", done: done("top_k", "A") });
    expect(s.panels.annealing.error).toBe("boom");
    expect(s.end?.llm_ms).toBe(1);
  });

  it("Stop keeps what was written and marks unfinished panels", () => {
    const s = run([
      ...start,
      { type: "event", event: { event: "token", data: { panel: "top_k", text: "half" } } },
      { type: "event", event: { event: "done", data: done("annealing", "B") } },
      { type: "stopped" },
    ]);
    expect(s.phase).toBe("finished");
    expect(s.panels.top_k).toEqual({ text: "half", error: "Stopped." });
    expect(s.panels.annealing.error).toBeUndefined();
    expect(s.error).toBeUndefined();
  });

  it("a lost connection is reported in the panels", () => {
    const s = run([...start, { type: "streamEnded" }]);
    expect(s.panels.top_k.error).toMatch("connection was lost");
  });

  it("a question that fails before any chunks shows one message", () => {
    const s = run([{ type: "start", question: "q" }, { type: "failed", message: "no documents are loaded yet" }]);
    expect(s.error).toBe("no documents are loaded yet");
    expect(s.panels.top_k.error).toBeUndefined();
    expect(run([{ type: "start", question: "q" }, { type: "stopped" }]).error).toBe("Stopped.");
  });

  it("a new question starts clean", () => {
    const s = run([...start, { type: "failed", message: "x" }, { type: "start", question: "next" }]);
    expect(s).toEqual({ phase: "searching", question: "next", panels: { top_k: { text: "" }, annealing: { text: "" } } });
  });
});
