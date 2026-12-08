// Small pure helpers for showing answers, times and the difference between the panels.
import type { Candidate, Chunk, Retrieval } from "./types";

export type Segment = { kind: "text" | "bold"; text: string } | { kind: "cite"; n: number };

/** Answer text -> plain text, **bold** and [n] citations (shown as clickable badges). */
export function segments(answer: string): Segment[] {
  const out: Segment[] = [];
  let last = 0;
  // [1], or 【1】 / 【1†L3】 as gpt-oss sometimes writes
  for (const m of answer.matchAll(/\*\*([^*\n]+)\*\*|\[(\d+)\]|【(\d+)[^】]*】/g)) {
    const at = m.index ?? 0;
    if (at > last) out.push({ kind: "text", text: answer.slice(last, at) });
    if (m[1] !== undefined) out.push({ kind: "bold", text: m[1] });
    else out.push({ kind: "cite", n: Number(m[2] ?? m[3]) });
    last = at + m[0].length;
  }
  if (last < answer.length) out.push({ kind: "text", text: answer.slice(last) });
  return out;
}

/** 0.012 -> "0.01 ms", 21.4 -> "21 ms", 1530 -> "1.5 s", null -> "–" */
export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "–";
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function where(c: Pick<Chunk, "source" | "page">): string {
  return c.page === null ? c.source : `${c.source} p.${c.page}`;
}

export interface Difference {
  dropped: Candidate[]; // in top-K, not in annealing
  added: Candidate[]; // in annealing, not in top-K
  droppedCopies: number; // dropped chunks that were copies of another top-K chunk
}

export function difference(r: Retrieval): Difference {
  const copies = new Set(r.top_k.chunks.filter((c) => c.duplicate_of !== null).map((c) => c.id));
  const dropped = r.candidates.filter((c) => c.in_top_k && !c.in_annealing);
  return {
    dropped,
    added: r.candidates.filter((c) => c.in_annealing && !c.in_top_k),
    droppedCopies: dropped.filter((c) => copies.has(c.id)).length,
  };
}

/** One sentence for the banner above the panels. */
export function differenceSentence(r: Retrieval): string {
  const d = difference(r);
  const k = r.top_k.chunks.length;
  if (!d.dropped.length) return `Both panels picked the same ${k} chunks, so any difference in the answers is down to the LLM.`;
  const copyOf = new Map(r.top_k.chunks.map((c) => [c.id, c.duplicate_of]));
  const label = (c: Candidate) => {
    const of = copyOf.get(c.id);
    return of === null || of === undefined ? `#${c.rank}` : `#${c.rank} (copy of #${of})`;
  };
  return `Annealing kept ${k - d.dropped.length} of the ${k} top-K chunks. It left out ${d.dropped.map(label).join(", ")} and used ${d.added
    .map((c) => `#${c.rank}`)
    .join(", ")} instead.`;
}
