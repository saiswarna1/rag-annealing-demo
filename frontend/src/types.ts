// Shapes of the backend's JSON (see backend/retrieval/retriever.py and backend/answering.py).

export type PanelName = "top_k" | "annealing";
export const PANELS: PanelName[] = ["top_k", "annealing"];

export interface Chunk {
  id: string;
  rank: number; // 1 = most similar to the question
  similarity: number;
  source: string;
  page: number | null;
  chunk: number | null;
  text: string;
  duplicate_of: number | null; // rank of an earlier chosen chunk with the same text
}

export interface Candidate extends Omit<Chunk, "text" | "duplicate_of"> {
  in_top_k: boolean;
  in_annealing: boolean;
}

export interface Stats {
  avg_similarity: number;
  avg_pair_similarity: number | null;
  max_pair_similarity: number | null;
  near_duplicate_pairs: number;
  sources: number;
}

export interface Selection {
  method: PanelName;
  select_ms: number;
  energy: number;
  stats: Stats;
  chunks: Chunk[];
  found_by_runs?: number;
  runs?: number;
  device?: "gpu" | "cpu"; // annealing only: where it ran
  device_note?: string | null; // annealing only: why the GPU was not used
}

export interface Retrieval {
  question: string;
  llm_model: string;
  settings: {
    embed_model: string;
    candidates_n: number;
    top_k: number;
    anneal_beta: number;
    anneal_reads: number;
    anneal_steps: number;
    anneal_rescale: boolean;
    anneal_device?: "auto" | "cpu";
  };
  timings_ms: { embed: number; search: number };
  candidates: Candidate[];
  top_k: Selection;
  annealing: Selection;
}

export interface Done {
  panel: PanelName;
  answer: string;
  cited: number[];
  says_no_answer: boolean;
  timings_ms: {
    first_token: number | null;
    total: number;
    ollama_wait: number | null;
    prompt: number | null;
    generate: number | null;
  };
  prompt_tokens: number | null;
  answer_tokens: number | null;
  tokens_per_sec: number | null;
  stopped_because: string | null;
  warnings?: string[];
}

export interface End {
  llm_ms: number;
  ran_in_parallel: boolean | null;
  note?: string;
}

export type AskEvent =
  | { event: "retrieval"; data: Retrieval }
  | { event: "thinking"; data: { panel: PanelName } } // the model thinks before answering
  | { event: "token"; data: { panel: PanelName; text: string } }
  | { event: "done"; data: Done }
  | { event: "error"; data: { panel: PanelName; message: string } }
  | { event: "end"; data: End };

export interface Health {
  status: "ok" | "error";
  llm_model: string;
  embed_model: string;
  collection: string;
  chunks: number | null;
  checks: { name: string; ok: boolean; detail: string }[];
}
