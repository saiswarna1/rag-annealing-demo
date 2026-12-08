// The split screen: one question, two ways of picking chunks, two answers side by side.
import { useEffect, useReducer, useRef, useState, type FormEvent } from "react";
import { ask, getHealth } from "./api";
import { differenceSentence, formatMs } from "./format";
import { Panel } from "./Panel";
import { initialState, reducer } from "./state";
import type { Health } from "./types";

const EXAMPLES = [
  "What is the warranty period for the air conditioner?",
  "What energy saving features do the air conditioners have?",
  "How does the air purifier clean the air?",
  "Is the AC outdoor unit safe in heavy rain and against fire?",
];

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [input, setInput] = useState(() => new URLSearchParams(window.location.search).get("q") ?? "");
  const [state, dispatch] = useReducer(reducer, initialState);
  const current = useRef<AbortController | null>(null);
  const started = useRef(false);
  const busy = state.phase === "searching" || state.phase === "answering";

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch((e: Error) => setHealthError(e.message));
  }, []);

  // A link with ?q=... asks that question straight away.
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const q = new URLSearchParams(window.location.search).get("q");
    if (q?.trim()) void run(q);
  }, []);

  async function run(raw: string) {
    const question = raw.trim();
    if (!question) return;
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    const mine = () => current.current === controller;
    dispatch({ type: "start", question });
    window.history.replaceState(null, "", `?q=${encodeURIComponent(question)}`);
    try {
      await ask(question, controller.signal, (event) => mine() && dispatch({ type: "event", event }));
      if (mine()) dispatch({ type: "streamEnded" });
    } catch (err) {
      if (!mine()) return; // a newer question replaced this one
      if (controller.signal.aborted) dispatch({ type: "stopped" });
      else dispatch({ type: "failed", message: err instanceof Error ? err.message : String(err) });
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    void run(input);
  }

  const r = state.retrieval;
  return (
    <div className="page">
      <header className="top">
        <div>
          <h1>RAG Optimisation</h1>
          <p className="muted">Same question, same documents, same LLM. Only the way the chunks are picked differs.</p>
        </div>
        <HealthBadge health={health} error={healthError} />
      </header>

      <form className="ask" onSubmit={submit}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about your documents…"
          maxLength={2000}
          autoFocus
          aria-label="Question"
        />
        {busy ? (
          <button type="button" className="stop" onClick={() => current.current?.abort()}>
            Stop
          </button>
        ) : (
          <button type="submit" disabled={!input.trim()}>
            Ask both
          </button>
        )}
      </form>
      <div className="examples">
        {EXAMPLES.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => {
              setInput(q);
              void run(q);
            }}
          >
            {q}
          </button>
        ))}
      </div>

      {state.error && <div className="notice error big">{state.error}</div>}

      {r && (
        <div className="summary">
          <p>
            <strong>Both panels:</strong> question embedded with {r.settings.embed_model} in {formatMs(r.timings_ms.embed)} → Chroma
            returned the {r.candidates.length} closest chunks in {formatMs(r.timings_ms.search)} → each panel gives{" "}
            {r.settings.top_k} of them to {r.llm_model}.
          </p>
          <p>{differenceSentence(r)}</p>
          {state.end?.note && <p className="muted">{state.end.note}</p>}
          {state.end?.ran_in_parallel && <p className="muted">Both answers were written at the same time.</p>}
        </div>
      )}

      {state.phase !== "idle" && !state.error && (
        <main className="panels">
          <Panel name="top_k" retrieval={r} panel={state.panels.top_k} other={state.panels.annealing} phase={state.phase} end={state.end} />
          <Panel name="annealing" retrieval={r} panel={state.panels.annealing} other={state.panels.top_k} phase={state.phase} end={state.end} />
        </main>
      )}
    </div>
  );
}

function HealthBadge({ health, error }: { health: Health | null; error: string | null }) {
  if (error) return <div className="health bad">{error}</div>;
  if (!health) return <div className="health">Checking…</div>;
  const failed = health.checks.filter((c) => !c.ok);
  return (
    <div className={`health ${failed.length ? "bad" : "ok"}`} title={health.checks.map((c) => `${c.name}: ${c.detail}`).join("\n")}>
      <span className="dot" />
      {failed.length
        ? `Problem: ${failed.map((c) => `${c.name} - ${c.detail}`).join("; ")}`
        : `LLM ${health.llm_model} · embeddings ${health.embed_model} · ${health.chunks ?? 0} chunks`}
    </div>
  );
}
