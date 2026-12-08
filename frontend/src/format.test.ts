import { describe, expect, it } from "vitest";
import { difference, differenceSentence, formatMs, segments } from "./format";
import type { Retrieval } from "./types";

describe("segments", () => {
  it("finds citations and bold text", () => {
    expect(segments("The **warranty** is 5 years [1][3].")).toEqual([
      { kind: "text", text: "The " },
      { kind: "bold", text: "warranty" },
      { kind: "text", text: " is 5 years " },
      { kind: "cite", n: 1 },
      { kind: "cite", n: 3 },
      { kind: "text", text: "." },
    ]);
  });
  it("reads gpt-oss style citations too", () => {
    expect(segments("A【1】 B【3†L2-L4】")).toEqual([
      { kind: "text", text: "A" },
      { kind: "cite", n: 1 },
      { kind: "text", text: " B" },
      { kind: "cite", n: 3 },
    ]);
  });
  it("leaves half-written text alone", () => {
    expect(segments("Some **bold not closed yet [2")).toEqual([{ kind: "text", text: "Some **bold not closed yet [2" }]);
    expect(segments("")).toEqual([]);
  });
});

it("formats times", () => {
  expect([formatMs(0.012), formatMs(21.4), formatMs(1530), formatMs(null), formatMs(undefined)]).toEqual([
    "0.01 ms", "21 ms", "1.5 s", "–", "–",
  ]);
});

function retrieval(topK: number[], anneal: number[], copies: Record<number, number> = {}): Retrieval {
  const ranks = [...new Set([...topK, ...anneal])].sort((a, b) => a - b);
  const chunk = (rank: number) => ({ id: `c${rank}`, rank, similarity: 0.5, source: "a.pdf", page: 1, chunk: 0, text: "t", duplicate_of: copies[rank] ?? null });
  const sel = (ids: number[]) => ({ method: "top_k" as const, select_ms: 0, energy: 0, chunks: ids.map(chunk),
    stats: { avg_similarity: 0, avg_pair_similarity: null, max_pair_similarity: null, near_duplicate_pairs: 0, sources: 1 } });
  return {
    question: "q", llm_model: "m", timings_ms: { embed: 1, search: 1 },
    settings: { embed_model: "e", candidates_n: 8, top_k: topK.length, anneal_beta: 0.5, anneal_reads: 20, anneal_steps: 1000, anneal_rescale: true },
    candidates: ranks.map((rank) => ({ id: `c${rank}`, rank, similarity: 0.5, source: "a.pdf", page: 1, chunk: 0,
      in_top_k: topK.includes(rank), in_annealing: anneal.includes(rank) })),
    top_k: sel(topK), annealing: { ...sel(anneal), method: "annealing" },
  };
}

describe("difference between the panels", () => {
  it("names the swapped chunks and counts the copies left out", () => {
    const r = retrieval([1, 2, 3, 4, 5], [1, 2, 4, 6, 8], { 3: 2, 5: 4 });
    const d = difference(r);
    expect(d.dropped.map((c) => c.rank)).toEqual([3, 5]);
    expect(d.added.map((c) => c.rank)).toEqual([6, 8]);
    expect(d.droppedCopies).toBe(2);
    expect(differenceSentence(r)).toBe(
      "Annealing kept 3 of the 5 top-K chunks. It left out #3 (copy of #2), #5 (copy of #4) and used #6, #8 instead.",
    );
  });
  it("says so when both panels picked the same chunks", () => {
    expect(differenceSentence(retrieval([1, 2], [1, 2]))).toMatch("Both panels picked the same 2 chunks");
    expect(differenceSentence(retrieval([1, 2, 3], [1, 2, 4]))).toBe(
      "Annealing kept 2 of the 3 top-K chunks. It left out #3 and used #4 instead.",
    );
  });
});
