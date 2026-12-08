"""
Step 8: how good are the ANSWERS of each panel? Run it on this machine (not in Docker),
while the app is running:

    python3 evaluation/evaluate.py                    # all questions (16 take about 10 minutes)
    python3 evaluation/evaluate.py --only Q01 Q05     # some of them
    python3 evaluation/evaluate.py --answers evaluation/results/<run>/answers.json   # judge again only

1. Every question in evaluation/questions.json is asked through the running app
   (POST /api/ask), exactly as the web page asks it, and both answers are kept.
2. A judge model (default gpt-oss:20b - larger than, and different from, the model
   that writes the answers) grades every answer:
     - which of the hand-written reference facts it contains
     - statements NOT supported by the chunks that panel gave the LLM (made up)
     - statements that contradict the reference facts (wrong)
   and compares the two answers to each question side by side - twice, with the order
   swapped, because judges tend to prefer whichever answer they read first. A panel only
   wins a question if it wins both times; otherwise it is a tie.
3. Measured without a judge: repeated chunks sent to the LLM, how much distinct relevant
   information the chunks hold (step 5's labels), how many cited chunks are relevant,
   "the documents do not answer this" replies, and times.

Results go to evaluation/results/<date_time>/ (answers.json, judgements.json, report.md);
the report is also copied to evaluation/REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

HERE = Path(__file__).resolve().parent
PANELS = ("top_k", "annealing")
NAMES = {"top_k": "Top-K", "annealing": "Annealing"}

GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {"type": "object", "properties": {
            "fact": {"type": "integer"}, "quote": {"type": "string"}, "stated": {"type": "boolean"}},
            "required": ["fact", "quote", "stated"]}},
        "unsupported": {"type": "array", "items": {"type": "string"}},
        "wrong": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["facts", "unsupported", "wrong"],
}
COMPARE_SCHEMA = {
    "type": "object",
    "properties": {"better": {"type": "string", "enum": ["1", "2", "tie"]}, "reason": {"type": "string"}},
    "required": ["better", "reason"],
}
JUDGE_SYSTEM = ("You grade answers in a test of a question-answering system for product documents. "
                "Be strict and literal, and reply with JSON only.")


# --- 1. asking the app ------------------------------------------------------------------------

def parse_sse(lines) -> list[tuple[str, dict]]:
    """Server-sent events -> [(event, data)]."""
    events, name, data = [], None, []
    for line in lines:
        line = line.rstrip("\r\n")
        if not line:
            if name and data:
                events.append((name, json.loads("\n".join(data))))
            name, data = None, []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if name and data:
        events.append((name, json.loads("\n".join(data))))
    return events


def ask(app: str, question: str) -> dict:
    with httpx.Client(timeout=httpx.Timeout(600, connect=10)) as client:
        with client.stream("POST", f"{app}/api/ask", json={"question": question}) as r:
            if r.status_code != 200:
                r.read()
                raise RuntimeError(f"/api/ask answered HTTP {r.status_code}: {r.text[:300]}")
            events = parse_sse(r.iter_lines())
    result = {"retrieval": None, "answers": {}, "errors": {}, "end": None}
    for name, data in events:
        if name == "retrieval":
            result["retrieval"] = data
        elif name == "done":
            result["answers"][data["panel"]] = data
        elif name == "error":
            result["errors"][data["panel"]] = data["message"]
        elif name == "end":
            result["end"] = data
    return result


# --- 2. the judge -----------------------------------------------------------------------------

def judge_call(ollama: str, model: str, prompt: str, schema: dict) -> dict:
    body = {"model": model, "stream": False, "format": schema, "think": "medium", "keep_alive": "2m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": 16384},
            "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}]}
    last = None
    for _ in range(3):   # a rare reply is not valid JSON: ask again
        r = httpx.post(f"{ollama}/api/chat", json=body, timeout=600)
        r.raise_for_status()
        try:
            return json.loads(r.json()["message"]["content"])
        except (json.JSONDecodeError, KeyError) as exc:
            last = exc
    raise RuntimeError(f"the judge did not reply with valid JSON: {last}")


def _facts_block(q: dict) -> str:
    facts = "\n".join(f"{i}. {f}" for i, f in enumerate(q["facts"], 1))
    note = f"\nNOTE FOR THE GRADER: {q['note']}" if q.get("note") else ""
    return f"QUESTION: {q['question']}\n\nREFERENCE FACTS (written by hand from the documents):\n{facts}{note}"


def grade_prompt(q: dict, chunks: list[dict], answer: str) -> str:
    passages = "\n\n".join(f"[{i}] {c['source']}" + (f" p.{c['page']}" if c.get("page") is not None else "")
                           + f"\n{c['text'].strip()}" for i, c in enumerate(chunks, 1))
    return f"""{_facts_block(q)}

PASSAGES THE ANSWERING MODEL WAS GIVEN:
{passages}

ANSWER TO GRADE:
\"\"\"{answer.strip()}\"\"\"

Tasks:
1. For each reference fact (numbered above), is it stated in the answer? Different wording is fine;
   a fact that is only partly stated counts as not stated. In "quote", copy the exact words of the
   answer that state it (empty if not stated).
2. List the statements in the answer that are NOT supported by the passages (made up, or outside
   knowledge). Ignore the [n] citation markers and polite filler. A reply that the documents do not
   answer the question is not a statement: do not list it.
3. List the statements in the answer that CONTRADICT the reference facts or the note.
Use empty lists when there is nothing to list."""


def compare_prompt(q: dict, first: str, second: str) -> str:
    return f"""{_facts_block(q)}

ANSWER 1:
\"\"\"{first.strip()}\"\"\"

ANSWER 2:
\"\"\"{second.strip()}\"\"\"

Which answer is better for the person who asked? Judge correctness first (wrong or made-up
statements are bad), then how many of the reference facts it gives, then clarity. Length alone
is not a reason to prefer an answer. If they are about equally good, reply "tie"."""


def _plain(text: str) -> str:
    text = re.sub(r"\[\d+\]|【[^】]*】", " ", text.lower())
    return " ".join(re.sub(r"[^\w%°.+-]+", " ", text).split()).strip(" .")


def checked(grade: dict, answer: str, n_facts: int) -> dict:
    """A fact only counts if the judge quoted words that really are in the answer (stops the
    judge from crediting facts the answer does not give). Blank list entries are dropped."""
    plain = _plain(answer)
    stated = {}
    for f in grade.get("facts", []):
        # The judge shortens long quotes with "...": every piece must be in the answer.
        pieces = [x for x in (_plain(piece) for piece in re.split(r"\.\.\.|…", f.get("quote") or "")) if x]
        stated[int(f["fact"])] = bool(f.get("stated")) and bool(pieces) and all(x in plain for x in pieces)
    return {**grade,
            "stated": [stated.get(i, False) for i in range(1, n_facts + 1)],
            "unsupported": [x for x in grade.get("unsupported", [])
                            if x.strip() and "do not answer this" not in x.lower()],   # a refusal is not a claim
            "wrong": [x for x in grade.get("wrong", []) if x.strip()]}


def verdict(first_run: str, second_run: str) -> tuple[str, bool]:
    """Run 1 shows top-K as answer 1; run 2 shows annealing as answer 1.
    Returns (winner or "tie", whether both runs agreed)."""
    one = {"1": "top_k", "2": "annealing"}.get(first_run, "tie")
    two = {"1": "annealing", "2": "top_k"}.get(second_run, "tie")
    return (one, True) if one == two else ("tie", False)


def judge_question(ollama: str, model: str, q: dict, asked: dict) -> dict:
    out = {"grades": {}, "compare": None}
    for panel in PANELS:
        done = asked["answers"].get(panel)
        if done:
            chunks = asked["retrieval"][panel]["chunks"]
            g = judge_call(ollama, model, grade_prompt(q, chunks, done["answer"]), GRADE_SCHEMA)
            out["grades"][panel] = checked(g, done["answer"], len(q["facts"]))
    if all(asked["answers"].get(p) for p in PANELS):
        a, b = (asked["answers"][p]["answer"] for p in PANELS)
        r1 = judge_call(ollama, model, compare_prompt(q, a, b), COMPARE_SCHEMA)
        r2 = judge_call(ollama, model, compare_prompt(q, b, a), COMPARE_SCHEMA)
        winner, consistent = verdict(r1["better"], r2["better"])
        out["compare"] = {"winner": winner, "consistent": consistent, "runs": [r1, r2]}
    return out


# --- 3. measures without a judge --------------------------------------------------------------

def chunk_scores(retrieval: dict, panel: str, grades: dict, group_of: dict, k: int) -> dict:
    """Step 5's measure: distinct relevant information in the chunks (copies count once),
    divided by the best possible with k chunks from the same candidates."""
    def group(cid):
        return group_of.get(cid, f"unknown:{cid}")
    pool = list(dict.fromkeys(group(c["id"]) for c in retrieval["candidates"]))
    ideal = sum(sorted((grades.get(g, 0) for g in pool), reverse=True)[:k])
    seen = list(dict.fromkeys(group(c["id"]) for c in retrieval[panel]["chunks"]))
    gain = sum(grades.get(g, 0) for g in seen)
    return {"gain": gain, "ideal": ideal, "ndg": gain / ideal if ideal else None,
            "relevant_groups": sum(grades.get(g, 0) > 0 for g in seen),
            "unknown_chunks": sum(g.startswith("unknown:") for g in seen)}


def cited_relevant(retrieval: dict, panel: str, cited: list[int], grades: dict, group_of: dict) -> tuple[int, int]:
    """(relevant cited passages, cited passages)."""
    chunks = retrieval[panel]["chunks"]
    ids = [chunks[n - 1]["id"] for n in cited if 1 <= n <= len(chunks)]
    return sum(grades.get(group_of.get(i, ""), 0) > 0 for i in ids), len(ids)


# --- the report -------------------------------------------------------------------------------

def summarise(questions: list[dict], asked: dict, judged: dict, labels: dict) -> dict:
    s = {p: {"facts": 0, "facts_total": 0, "unsupported_answers": 0, "unsupported_statements": 0,
             "wrong_answers": 0, "no_answer": 0, "failed": 0, "cited_relevant": 0, "cited": 0,
             "dup_pairs": 0, "ndg": [], "select_ms": [], "llm_ms": [], "tokens": []} for p in PANELS}
    wins = {"top_k": 0, "annealing": 0, "tie": 0, "inconsistent": 0}
    rows = []
    for q in questions:
        a, j = asked[q["id"]], judged.get(q["id"], {"grades": {}, "compare": None})
        k = a["retrieval"]["settings"]["top_k"]
        row = {"id": q["id"], "question": q["question"], "facts": len(q["facts"])}
        for p in PANELS:
            t, done, grade = s[p], a["answers"].get(p), j["grades"].get(p)
            sel = a["retrieval"][p]
            t["dup_pairs"] += sel["stats"]["near_duplicate_pairs"]
            sc = chunk_scores(a["retrieval"], p, labels["grades"][q["id"]], labels["group_of_id"], k)
            if sc["ndg"] is not None:
                t["ndg"].append(sc["ndg"])
            t["select_ms"].append(sel["select_ms"])
            t["facts_total"] += len(q["facts"])
            if not done:
                t["failed"] += 1
                row[p] = {"facts": 0, "failed": True}
                continue
            tm = done["timings_ms"]
            if tm.get("prompt") is not None and tm.get("generate") is not None:
                t["llm_ms"].append(tm["prompt"] + tm["generate"])
            t["tokens"].append(done.get("answer_tokens") or 0)
            t["no_answer"] += bool(done.get("says_no_answer"))
            rel, cit = cited_relevant(a["retrieval"], p, done.get("cited", []), labels["grades"][q["id"]],
                                      labels["group_of_id"])
            t["cited_relevant"] += rel
            t["cited"] += cit
            n_facts = sum(grade["stated"]) if grade else 0
            t["facts"] += n_facts
            if grade:
                t["unsupported_answers"] += bool(grade["unsupported"])
                t["unsupported_statements"] += len(grade["unsupported"])
                t["wrong_answers"] += bool(grade["wrong"])
            row[p] = {"facts": n_facts, "dup_pairs": sel["stats"]["near_duplicate_pairs"],
                      "ndg": sc["ndg"], "no_answer": bool(done.get("says_no_answer")),
                      "unsupported": len(grade["unsupported"]) if grade else None,
                      "wrong": len(grade["wrong"]) if grade else None}
        direct = [any(labels["grades"][q["id"]].get(labels["group_of_id"].get(ch["id"], ""), 0) == 2
                      for ch in a["retrieval"][p]["chunks"]) for p in PANELS]
        row["both_had_direct"] = all(direct)
        c = j.get("compare")
        if c:
            wins[c["winner"]] += 1
            wins["inconsistent"] += not c["consistent"]
            row["winner"] = c["winner"]
        rows.append(row)
    return {"panels": s, "wins": wins, "rows": rows}


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}% ({a}/{b})" if b else "–"


def _median(values: list[float]) -> Optional[float]:
    return statistics.median(values) if values else None


def _ms(v: Optional[float]) -> str:
    if v is None:
        return "–"
    return f"{v:.2f} ms" if v < 1 else f"{v:.0f} ms" if v < 1000 else f"{v / 1000:.1f} s"


def report(summary: dict, meta: dict) -> str:
    s, w, n = summary["panels"], summary["wins"], len(summary["rows"])
    tk, an = s["top_k"], s["annealing"]
    mean = lambda v: f"{sum(v) / len(v):.2f}" if v else "–"
    lines = [
        "# Step 8: answer quality, top-K vs quantum-inspired annealing",
        "",
        f"Run {meta['when']} · {n} questions · answers by **{meta['llm_model']}** · "
        f"embeddings {meta['embed_model']} · judge **{meta['judge_model']}** · "
        f"{meta['settings']['candidates_n']} candidates → {meta['settings']['top_k']} chunks · "
        f"ANNEAL_BETA {meta['settings']['anneal_beta']}",
        "",
        "## Results",
        "",
        "| Measure | Top-K | Annealing |",
        "|---|---|---|",
        f"| **Judge preferred the answer** (won both orders) | {w['top_k']} | {w['annealing']} |",
        f"| Ties (incl. {w['inconsistent']} where the judge changed its mind when the order was swapped) | {w['tie']} | {w['tie']} |",
        f"| **Reference facts in the answer** | {_pct(tk['facts'], tk['facts_total'])} | {_pct(an['facts'], an['facts_total'])} |",
        f"| Answers with made-up statements (not in its chunks) | {tk['unsupported_answers']} | {an['unsupported_answers']} |",
        f"| Answers with wrong statements | {tk['wrong_answers']} | {an['wrong_answers']} |",
        f"| \"The documents do not answer this\" replies | {tk['no_answer']} | {an['no_answer']} |",
        f"| Cited chunks that are relevant | {_pct(tk['cited_relevant'], tk['cited'])} | {_pct(an['cited_relevant'], an['cited'])} |",
        f"| **Repeated chunks sent to the LLM** (pairs, all questions) | {tk['dup_pairs']} | {an['dup_pairs']} |",
        f"| Distinct relevant information in the chunks (step 5 score, 1.0 = best possible) | {mean(tk['ndg'])} | {mean(an['ndg'])} |",
        f"| Time to pick the chunks (median) | {_ms(_median(tk['select_ms']))} | {_ms(_median(an['select_ms']))} |",
        f"| LLM time, reading + writing (median) | {_ms(_median(tk['llm_ms']))} | {_ms(_median(an['llm_ms']))} |",
        f"| Answer length (median tokens) | {_median(tk['tokens']) or '–'} | {_median(an['tokens']) or '–'} |",
    ]
    if tk["failed"] or an["failed"]:
        lines.append(f"| Answers that failed | {tk['failed']} | {an['failed']} |")
    decided = [r for r in summary["rows"] if r.get("winner") in PANELS]
    if decided:
        same = sum(r["both_had_direct"] for r in decided)
        lines += ["", f"In {same} of the {len(decided)} questions the judge decided, both panels had a chunk that "
                      "answers the question directly; there the winner was decided by how the answering LLM used "
                      "its chunks (for example leaving out a fact, or wrongly replying that the documents do not "
                      "answer), not by which chunks it got."]
    lines += ["", "## Per question", "",
              "| # | Question | Facts top-K | Facts annealing | Repeated pairs top-K / annealing | Judge prefers |",
              "|---|---|---|---|---|---|"]
    for r in summary["rows"]:
        def cell(p):
            x = r.get(p, {})
            if x.get("failed"):
                return "failed"
            extra = " (no answer)" if x.get("no_answer") else ""
            return f"{x['facts']}/{r['facts']}{extra}"
        dups = f"{r.get('top_k', {}).get('dup_pairs', '–')} / {r.get('annealing', {}).get('dup_pairs', '–')}"
        lines.append(f"| {r['id']} | {r['question']} | {cell('top_k')} | {cell('annealing')} | {dups} | "
                     f"{NAMES.get(r.get('winner'), 'tie') if r.get('winner') else '–'} |")
    lines += [
        "",
        "## How this was measured",
        "",
        "- Every question was asked through the running app (`POST /api/ask`), the same way the web page asks it. "
        "Both panels use the same LLM, settings and instructions; only the chunks differ.",
        "- Reference facts (evaluation/questions.json) were written by hand from the documents. "
        f"The judge ({meta['judge_model']}) decided which facts each answer contains, and which statements "
        "are not supported by the chunks that panel gave the LLM, or contradict the facts.",
        "- For \"judge preferred\", the judge saw both answers twice, in both orders. A panel only wins a question "
        "if it wins both times.",
        "- Repeated chunks, the step 5 score and \"cited chunks that are relevant\" use step 5's chunk labels "
        "(evaluation/chunk_labels.json), with no judge involved.",
        "",
        "## Limits",
        "",
        f"- {n} questions is a small test: one or two answers changing would move the totals noticeably.",
        "- One judge model; LLM judges make mistakes. Check the details in judgements.json.",
        "- Q15's answer cannot be read reliably from the PDF text (the timeline lost its layout).",
    ]
    return "\n".join(lines) + "\n"


# --- main -------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python3 evaluation/evaluate.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--app", default="http://localhost:8000", help="the running backend")
    p.add_argument("--ollama", default="http://localhost:11434", help="Ollama, for the judge")
    p.add_argument("--judge", default="gpt-oss:20b", help="judge model (installed in Ollama)")
    p.add_argument("--only", nargs="+", metavar="Q", help="only these question ids, e.g. Q01 Q05")
    p.add_argument("--answers", type=Path, help="judge an earlier run's answers.json instead of asking again")
    p.add_argument("--rescore", type=Path, metavar="RUN_DIR",
                   help="rebuild an earlier run's report from its saved answers and judgements (no judge calls)")
    args = p.parse_args(argv)

    missing = [name for name in ("questions.json", "chunk_labels.json") if not (HERE / name).exists()]
    if missing:
        print(f"Missing in evaluation/: {', '.join(missing)}. These files are written for your own "
              "documents, so they are not in the repository.")
        return 1
    questions = json.loads((HERE / "questions.json").read_text())["questions"]
    if args.only:
        questions = [q for q in questions if q["id"] in set(args.only)]
        if not questions:
            print("No such question ids.")
            return 1
    labels = json.loads((HERE / "chunk_labels.json").read_text())
    if args.rescore:
        asked = json.loads((args.rescore / "answers.json").read_text())
        judged = json.loads((args.rescore / "judgements.json").read_text())
        questions = [q for q in questions if q["id"] in asked and q["id"] in judged]
        for q in questions:
            for panel, g in judged[q["id"]]["grades"].items():
                judged[q["id"]]["grades"][panel] = checked(g, asked[q["id"]]["answers"][panel]["answer"], len(q["facts"]))
        (args.rescore / "judgements.json").write_text(json.dumps(judged, indent=1, ensure_ascii=False))
        _write_report(args.rescore, questions, asked, judged, labels, args.judge, args.rescore.name)
        return 0
    when = datetime.now().strftime("%Y-%m-%d_%H%M")
    out = HERE / "results" / when
    out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    if args.answers:
        asked = json.loads(args.answers.read_text())
        questions = [q for q in questions if q["id"] in asked]
    else:
        asked = {}
        print(f"1/2 Asking {len(questions)} questions through {args.app} ...")
        for q in questions:
            try:
                asked[q["id"]] = ask(args.app, q["question"])
            except (httpx.HTTPError, RuntimeError) as exc:
                print(f"Cannot ask {q['id']}: {exc}\nIs the app running? (docker compose up -d)")
                return 1
            a = asked[q["id"]]
            facts = " | ".join(f"{NAMES[p]}: {len(a['answers'].get(p, {}).get('answer', ''))} chars" for p in PANELS)
            print(f"  {q['id']} {facts}" + (f"  errors: {a['errors']}" if a["errors"] else ""))
    (out / "answers.json").write_text(json.dumps(asked, indent=1, ensure_ascii=False))

    print(f"2/2 Judging with {args.judge} (2 grades + 2 comparisons per question) ...")
    judged = {}
    for q in questions:
        try:
            judged[q["id"]] = judge_question(args.ollama, args.judge, q, asked[q["id"]])
        except (httpx.HTTPError, RuntimeError) as exc:
            print(f"The judge failed on {q['id']}: {exc}\nIs {args.judge} installed? (ollama list)")
            return 1
        j = judged[q["id"]]
        facts = " | ".join(f"{NAMES[p]} {sum(j['grades'][p]['stated'])}/{len(q['facts'])} facts"
                           for p in PANELS if p in j["grades"])
        win = j["compare"]["winner"] if j["compare"] else "-"
        print(f"  {q['id']} {facts} | preferred: {NAMES.get(win, win)}")
    (out / "judgements.json").write_text(json.dumps(judged, indent=1, ensure_ascii=False))

    _write_report(out, questions, asked, judged, labels, args.judge, when)
    print(f"Done in {(time.time() - started) / 60:.1f} min.")
    return 0


def _write_report(out: Path, questions, asked, judged, labels, judge: str, when: str) -> None:
    first = next(iter(asked.values()))["retrieval"]
    meta = {"when": when.replace("_", " "), "judge_model": judge, "llm_model": first["llm_model"],
            "embed_model": first["settings"]["embed_model"], "settings": first["settings"]}
    (out / "report.md").write_text(report(summarise(questions, asked, judged, labels), meta))
    shutil.copy(out / "report.md", HERE / "REPORT.md")
    print(f"Report: {HERE / 'REPORT.md'} (details in {out})")


if __name__ == "__main__":
    sys.exit(main())
