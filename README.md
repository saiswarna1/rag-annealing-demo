# RAG Chunk Picker: Top-K vs Annealing

Ask one question about your documents and get **two answers side by side**:

- **Left panel: top-K.** The usual RAG method. The LLM gets the 8 chunks that match the question best.
- **Right panel: quantum-inspired annealing.** The LLM gets the best *team* of 8 chunks: relevant, and no copies.

Everything runs on your own computer with Docker and [Ollama](https://ollama.com). No cloud services.

![Top-K sends 3 copies; annealing skips them and takes the next best chunks](docs/images/topk-vs-annealing.svg)

**Contents:** [The idea](#the-idea) · [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [Settings](#settings) · [Project structure](#project-structure)

---

## The idea

**RAG** (retrieval-augmented generation) lets an LLM answer from your documents:

1. Your files are cut into small pieces called **chunks**.
2. Each chunk is turned into an **embedding**: a list of numbers that stands for its meaning.
3. For each question, the chunks closest in meaning are given to the LLM as its source.

**The problem with top-K:** it picks the highest-scoring chunks one by one. If two chunks say the same thing, for example the same page in two versions of a brochure, it picks both. That wastes a place that could hold new information.

**What annealing does instead:** it scores a whole *set* of chunks and looks for the best set.

```
score of a set = relevance − repetition − copies
```

| Part | Meaning |
|---|---|
| Relevance | How well each chunk matches the question, added up. |
| Repetition | How much chunks in the set say the same thing. A small cost. |
| Copies | Two almost identical chunks cost 10, more than any chunk can add. So annealing never keeps both. |

Think of picking a sports team: top-K takes the 8 best players, even twins who play the same position. Annealing keeps one twin and gives the other place to the best player who adds something new.

> **Does annealing use different scores?** No. Both panels start from the **same 30 chunks** with the **same similarity scores**. Annealing just chooses them as a team, so it skips copies and takes the next-best chunks instead.

---

## How it works

### Architecture

![Architecture diagram](docs/images/architecture.svg)

| Part | What it does |
|---|---|
| **Frontend** | The split-screen web page (React), served by nginx on port 3000. |
| **Backend** | FastAPI on port 8000. Loads your documents and answers questions. |
| **ChromaDB** | The vector database. Stores every chunk with its embedding, file name and page. |
| **Ollama** | Runs the AI models on your computer: `qwen3-embedding:8b` makes embeddings, `gpt-oss:20b` writes answers. |
| **OCR** | Reads scanned PDFs and pictures (EasyOCR). It has no internet access. |

### 1. Adding a document

![Adding a document](docs/images/add-document.svg)

Just copy files into `data/raw/`. Supported: `.pdf`, `.docx`, `.txt`, `.md`, and pictures. To see exactly what was extracted and how it was cut, open `data/extracted_text/` and `data/chunks/`.

### 2. Asking a question

![Asking a question](docs/images/ask-question.svg)

Both panels use the same LLM, prompt and settings, so the **chunks are the only difference** between the two answers.

### How annealing finds the best set

There are 5,852,925 ways to pick 8 chunks out of 30, too slow to check one by one for every question. Annealing searches smartly:

1. **Start** with a set of 8 chunks (one run starts from top-K's 8, the others from random sets).
2. **Swap** one chunk in the set for one outside it.
3. **Keep** the swap if the score gets better. If it gets worse, keep it only sometimes: often at the start, almost never at the end.
4. **Repeat** 1,000 times, in 20 separate runs. The best set wins.

It takes about 8 ms on an NVIDIA GPU, or about 22 ms on the CPU (same result on both). The random seed is fixed, so the same question always gives the same result.

**Why "quantum-inspired"?** Finding the best set out of millions is the kind of problem quantum annealing computers are built for. No quantum computer is used here: the same idea runs as *simulated annealing* on a normal GPU (or the CPU if there is no GPU).

---

## Results

Tested with 31 questions on 7 product PDFs (50 chunks), with `TOP_K=8`:

| | Top-K | Annealing |
|---|---|---|
| Chunks that copy another chunk in the same answer | 80 of 248 | **0 of 248** |
| Kept the best (#1) chunk | 31 of 31 | 30 of 31 |

- On average both panels pick 5 of the same 8 chunks. Annealing swaps the other 3, mostly for chunks ranked #9 to #13.
- Checking all 5,852,925 possible sets for 32 questions showed annealing found the true best set every time.

**Honest note:** in this test, 44 of the 50 chunks came from two versions of the same brochure, so most of annealing's gain came from skipping copies. On documents without duplicates, the two panels will often pick similar chunks.

The full illustrated explanation, with charts, is in [docs/index.html](docs/index.html). Download it and open it in your browser.

---

## Quick start

### You need

- **Docker** with Docker Compose
- **Ollama** on the same computer, with both models:
  ```bash
  ollama pull gpt-oss:20b
  ollama pull qwen3-embedding:8b
  ```
  A GPU with about 16 GB of memory is recommended for `gpt-oss:20b`.
- **Optional:** an NVIDIA GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) makes annealing about 3 times faster (same result).
  Without one, delete the `COMPOSE_FILE=...` line from `.env` and annealing runs on the CPU.
- Ollama must accept connections from Docker. On Linux, run `sudo systemctl edit ollama` and add:
  ```ini
  [Service]
  Environment="OLLAMA_HOST=0.0.0.0"
  Environment="OLLAMA_NUM_PARALLEL=2"
  ```
  (`OLLAMA_NUM_PARALLEL=2` lets both answers be written at the same time.) Then run `sudo systemctl restart ollama`.

### Run

```bash
git clone https://github.com/saiswarna1/rag-annealing-demo.git
cd rag-annealing-demo
cp .env.example .env          # your local settings (never commit this file)
docker compose up -d --build  # the first build takes a while
```

1. Copy your documents into `data/raw/`.
2. Wait about a minute (or run `./scripts/sync_now.sh` to load them now).
3. Open **http://localhost:3000** and ask a question.

### Useful commands

| Command | What it does |
|---|---|
| `docker compose exec backend python3 -m backend.check` | Checks that everything is set up correctly |
| `./scripts/sync_now.sh` | Loads new or changed documents now |
| `docker compose exec backend python3 -m backend.compare "your question"` | Shows which chunks each panel picks |
| `python3 evaluation/evaluate.py` | Grades both panels' answers on your test questions. It needs `evaluation/questions.json` and `evaluation/chunk_labels.json`, which you write for your own documents (not included) |
| `docker compose up -d` | Applies changes after you edit `.env` |
| `docker compose down` | Stops everything |

API documentation: http://localhost:8000/docs

---

## Settings

Change these in `.env`, then run `docker compose up -d`.

| Setting | Default | What it changes |
|---|---|---|
| `TOP_K` | 5 | How many chunks each panel gives the LLM (the results above used 8) |
| `CANDIDATES_N` | 30 | How many chunks ChromaDB returns for both panels to pick from |
| `ANNEAL_BETA` | 0.5 | How strongly annealing avoids repetition (0 = only skip copies) |
| `ANNEAL_READS` / `ANNEAL_STEPS` | 20 / 1000 | Number of runs, and swaps per run |
| `ANNEAL_DEVICE` | auto | `auto` = NVIDIA GPU if one works, otherwise the CPU. `cpu` = always the CPU |
| `COMPOSE_FILE` | GPU on | Lets the backend container use the GPU. Delete this line on a machine without an NVIDIA GPU |
| `CHUNK_SIZE_CHARS` / `CHUNK_OVERLAP_CHARS` | 2000 / 200 | Chunk size, and text shared between neighbouring chunks |
| `LLM_MODEL` / `EMBED_MODEL` | gpt-oss:20b / qwen3-embedding:8b | The Ollama models |
| `OCR_ENABLED` | true | Read scanned PDFs and pictures |

---

## Project structure

```
backend/         FastAPI backend
  retrieval/     top-K, annealing (annealer.py, GPU version in gpu.py) and the set score (scoring.py)
  knowledge/     watches data/raw, reads files, makes chunks
frontend/        the split-screen web page (React + Vite)
ocr_service/     the OCR container (EasyOCR)
evaluation/      the answer-grading script
scripts/         helper scripts (sync_now.sh)
data/raw/        put your documents here (empty in this repo)
docs/            diagrams and the illustrated explanation
```
