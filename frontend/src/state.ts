// Everything the page shows about the current question, updated event by event.
import { PANELS, type AskEvent, type Done, type End, type PanelName, type Retrieval } from "./types";

export interface PanelState {
  text: string;
  thinking?: boolean; // the model is thinking before it answers
  done?: Done;
  error?: string;
}

export type Phase = "idle" | "searching" | "answering" | "finished";

export interface State {
  phase: Phase;
  question: string;
  retrieval?: Retrieval;
  panels: Record<PanelName, PanelState>;
  end?: End;
  error?: string; // the whole question failed (e.g. nothing loaded yet, Ollama down)
}

export type Action =
  | { type: "start"; question: string }
  | { type: "event"; event: AskEvent }
  | { type: "streamEnded" } // the connection closed (normally right after "end")
  | { type: "stopped" } // the user pressed Stop
  | { type: "failed"; message: string };

const emptyPanels = (): Record<PanelName, PanelState> => ({ top_k: { text: "" }, annealing: { text: "" } });

export const initialState: State = { phase: "idle", question: "", panels: emptyPanels() };

export function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "start":
      return { phase: "searching", question: action.question, panels: emptyPanels() };
    case "event":
      return onEvent(state, action.event);
    case "streamEnded":
      return state.phase === "finished" ? state : finish(state, "The connection was lost before the answer finished.");
    case "stopped":
      return { ...finish(state, "Stopped."), error: state.retrieval ? undefined : "Stopped." };
    case "failed":
      return { ...finish(state, action.message), error: state.retrieval ? undefined : action.message };
  }
}

function onEvent(state: State, e: AskEvent): State {
  switch (e.event) {
    case "retrieval":
      return { ...state, phase: "answering", retrieval: e.data };
    case "thinking":
      return withPanel(state, e.data.panel, { ...state.panels[e.data.panel], thinking: true });
    case "token": {
      const panel = state.panels[e.data.panel];
      return withPanel(state, e.data.panel, { ...panel, text: panel.text + e.data.text });
    }
    case "done":
      return withPanel(state, e.data.panel, { text: e.data.answer, done: e.data });
    case "error":
      return withPanel(state, e.data.panel, { ...state.panels[e.data.panel], error: e.data.message });
    case "end":
      return { ...state, phase: "finished", end: e.data };
  }
}

function withPanel(state: State, name: PanelName, panel: PanelState): State {
  return { ...state, panels: { ...state.panels, [name]: panel } };
}

/** Ends the question; panels still writing get `message` (their text so far is kept). */
function finish(state: State, message: string): State {
  if (state.phase === "idle") return state;
  const panels = { ...state.panels };
  if (state.retrieval) {
    for (const name of PANELS) {
      if (!panels[name].done && !panels[name].error) panels[name] = { ...panels[name], error: message };
    }
  }
  return { ...state, phase: "finished", panels };
}
