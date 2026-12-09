// One side of the split screen: the answer, how long each step took, and the chunks used.
import { useRef, useState } from "react";
import { formatMs, segments, where } from "./format";
import type { PanelState, Phase } from "./state";
import type { End, PanelName, Retrieval } from "./types";

interface Props {
  name: PanelName;
  retrieval?: Retrieval;
  panel: PanelState;
  other: PanelState;
  phase: Phase;
  end?: End;
}

const SNIPPET = 220;

export function Panel({ name, retrieval, panel, other, phase, end }: Props) {
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [flash, setFlash] = useState<number | null>(null);
  const items = useRef<(HTMLLIElement | null)[]>([]);
  const selection = retrieval?.[name];
  const k = retrieval?.settings.top_k ?? 5;
  const writing = phase === "answering" && !panel.done && !panel.error;

  function showPassage(n: number) {
    setExpanded((old) => new Set(old).add(n));
    setFlash(n);
    items.current[n - 1]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    window.setTimeout(() => setFlash((f) => (f === n ? null : f)), 1500);
  }

  function toggle(n: number) {
    setExpanded((old) => {
      const next = new Set(old);
      if (next.has(n)) next.delete(n);
      else next.add(n);
      return next;
    });
  }

  return (
    <section className={`panel panel-${name}`}>
      <header className="panel-head">
        <h2>{name === "top_k" ? `Traditional top-${k}` : "Quantum-inspired annealing"}</h2>
        <p>
          {name === "top_k"
            ? `The ${k} chunks most similar to the question, even if they repeat each other.`
            : `The set of ${k} chunks that best balances relevance and variety, found by simulated annealing.`}
        </p>
      </header>

      <div className="block">
        <h3>Answer</h3>
        <div className="answer" aria-live="polite">
          {phase === "searching" && <span className="muted">Finding chunks…</span>}
          {writing && !panel.text && <span className="muted">{panel.thinking ? "Thinking…" : "Waiting for the LLM…"}</span>}
          {segments(panel.text).map((s, i) =>
            s.kind === "cite" ? (
              <button key={i} className="cite" title="Show this chunk" onClick={() => showPassage(s.n)}>
                {s.n}
              </button>
            ) : s.kind === "bold" ? (
              <strong key={i}>{s.text}</strong>
            ) : (
              <span key={i}>{s.text}</span>
            ),
          )}
          {writing && panel.text && <span className="caret" />}
        </div>
        {panel.error && <div className="notice error">{panel.error}</div>}
        {panel.done?.warnings?.map((w) => (
          <div key={w} className="notice warn">
            {w}
          </div>
        ))}
      </div>

      {retrieval && selection && (
        <>
          <div className="block">
            <h3>Time per step</h3>
            <Timings retrieval={retrieval} name={name} panel={panel} other={other} end={end} />
          </div>

          <div className="block">
            <h3>Chunk quality</h3>
            <table className="facts">
              <tbody>
                <tr>
                  <th>Repeated chunks (near-copies)</th>
                  <td className={selection.stats.near_duplicate_pairs ? "bad" : "good"}>
                    {selection.stats.near_duplicate_pairs ? `${selection.stats.near_duplicate_pairs} pair(s)` : "none"}
                  </td>
                </tr>
                <tr>
                  <th>Different documents</th>
                  <td>{selection.stats.sources}</td>
                </tr>
                <tr>
                  <th title="Cosine similarity, higher = more on-topic">Avg. similarity to the question</th>
                  <td>{selection.stats.avg_similarity.toFixed(3)}</td>
                </tr>
                <tr>
                  <th title="Lower = the chunks say more different things">Avg. similarity between chunks</th>
                  <td>{selection.stats.avg_pair_similarity?.toFixed(3) ?? "–"}</td>
                </tr>
                <tr>
                  <th title="The score annealing minimises: minus relevance plus a penalty for repeated content">
                    Energy E (lower = better)
                  </th>
                  <td>{selection.energy.toFixed(3)}</td>
                </tr>
                {selection.device !== undefined && (
                  <tr>
                    <th>Annealing ran on</th>
                    <td title={selection.device_note ?? undefined}>
                      {selection.device.toUpperCase()}
                      {selection.device_note ? " (no usable GPU)" : ""}
                    </td>
                  </tr>
                )}
                {selection.runs !== undefined && (
                  <tr>
                    <th>Runs that found this set</th>
                    <td>
                      {selection.found_by_runs} of {selection.runs}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="block">
            <h3>Chunks given to the LLM</h3>
            <ol className="chunks">
              {selection.chunks.map((c, i) => {
                const n = i + 1;
                const candidate = retrieval.candidates.find((x) => x.id === c.id);
                const elsewhere = name === "top_k" ? candidate?.in_annealing : candidate?.in_top_k;
                const open = expanded.has(n);
                const flat = c.text.replace(/\s+/g, " ").trim(); // PDF line breaks make previews very tall
                const text = open ? c.text.trim() : flat.length <= SNIPPET ? flat : flat.slice(0, SNIPPET) + "…";
                return (
                  <li
                    key={c.id}
                    ref={(el) => {
                      items.current[i] = el;
                    }}
                    className={`chunk${c.duplicate_of !== null ? " dup" : ""}${flash === n ? " flash" : ""}`}
                  >
                    <button className="chunk-head" onClick={() => toggle(n)} aria-expanded={open}>
                      <span className="num">[{n}]</span>
                      <span className="rank" title="Rank by similarity to the question">#{c.rank}</span>
                      <span className="sim" title="Similarity to the question">{c.similarity.toFixed(3)}</span>
                      <span className="src">{where(c)}</span>
                      {c.duplicate_of !== null && <span className="badge red">copy of #{c.duplicate_of}</span>}
                      {!elsewhere && (
                        <span className={`badge ${name === "top_k" ? "grey" : "green"}`}>
                          {name === "top_k" ? "left out by annealing" : "not in top-K"}
                        </span>
                      )}
                      {panel.done?.cited.includes(n) && <span className="badge blue">cited</span>}
                    </button>
                    <p className={`chunk-text${open ? " open" : ""}`}>{text}</p>
                  </li>
                );
              })}
            </ol>
          </div>
        </>
      )}
    </section>
  );
}

function Timings({ retrieval, name, panel, other, end }: { retrieval: Retrieval; name: PanelName; panel: PanelState; other: PanelState; end?: End }) {
  const t = panel.done?.timings_ms;
  const pick = retrieval[name].select_ms;
  const shared = retrieval.timings_ms.embed + retrieval.timings_ms.search;
  const otherFirst = other.done?.timings_ms.first_token;
  const waited =
    end?.ran_in_parallel === false && t?.first_token != null && otherFirst != null && t.first_token > otherFirst;
  return (
    <>
      <table className="facts">
        <tbody>
          <tr>
            <th>Embed the question (shared)</th>
            <td>{formatMs(retrieval.timings_ms.embed)}</td>
          </tr>
          <tr>
            <th>Search Chroma, {retrieval.settings.candidates_n} candidates (shared)</th>
            <td>{formatMs(retrieval.timings_ms.search)}</td>
          </tr>
          <tr className="highlight">
            <th>
              {name === "top_k"
                ? "Pick the top chunks"
                : `Pick chunks by annealing${retrieval.annealing.device ? ` (${retrieval.annealing.device.toUpperCase()})` : ""}`}
            </th>
            <td>{formatMs(pick)}</td>
          </tr>
          <tr>
            <th>LLM: first word{waited ? " *" : ""}</th>
            <td>{formatMs(t?.first_token)}</td>
          </tr>
          <tr>
            <th>LLM: full answer{waited ? " *" : ""}</th>
            <td>{formatMs(t?.total)}</td>
          </tr>
          <tr className="total">
            <th>Total</th>
            <td>{t ? formatMs(shared + pick + t.total) : "–"}</td>
          </tr>
        </tbody>
      </table>
      {panel.done && (
        <p className="small muted">
          LLM work: reading {formatMs(t?.prompt)} + writing {formatMs(t?.generate)} · {panel.done.answer_tokens ?? "?"} tokens
          {panel.done.tokens_per_sec ? ` at ${Math.round(panel.done.tokens_per_sec)} tokens/s` : ""}
        </p>
      )}
      {waited && <p className="small muted">* includes waiting for the other panel's answer (Ollama wrote them one after the other).</p>}
    </>
  );
}
