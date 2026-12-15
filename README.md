# LegalAssistant

A retrieval-augmented assistant for Indian statutory law (BNS, BNSS, BSA, the Constitution,
Consumer Protection Act, IT Act, Motor Vehicles Act, POSH Act). Answers are grounded in the
retrieved statute text, cite the act and section, and refuse when the text doesn't cover the
question.

Two providers do two different jobs:

| Job | Provider | Why |
|---|---|---|
| Embeddings (text → vector, for search) | Local `sentence-transformers` (HuggingFace) | Groq has no embeddings API; runs on CPU, free, no key |
| Chat generation (context → answer) | Groq (`ChatGroq`) | Fast, free-tier API |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your key in .env  (free key: https://console.groq.com)
python build_knowledge_base.py     # one-time: builds chroma_db_legal_bot_part1/ (~75 s, no key needed)
```

The first build downloads the ~80 MB embedding model from HuggingFace; after that it runs offline.
Delete `chroma_db_legal_bot_part1/` before rebuilding, otherwise Chroma appends to the old data.

## Running

```bash
streamlit run app.py                                   # chat UI
python -m legalassistant "What is the punishment for theft?"   # one question from the terminal
python eval_rag.py --retrieval-only                    # evaluate retrieval (free, fast)
python eval_rag.py --judge --ctx-eval                  # full evaluation incl. LLM grading
python eval_rag.py --help
```

## Project layout

```
app.py                      Streamlit UI (entry point)
build_knowledge_base.py     builds the index (entry point)
eval_rag.py                 runs the evaluation (entry point)

legalassistant/
  config.py                 every setting: paths, models, chunk sizes, k, retrieval mode
  acts.py                   registry of the indexed acts (display names, eval keys)
  vectorstore.py            embedding model + opening the Chroma store
  logging_config.py         logging setup (only entry points call it)
  ingestion/                PDF -> text -> cleaned text -> chunks -> Chroma
      extract.py clean.py patterns.py splitters.py definitions.py chunking.py pipeline.py
  retrieval/                vector + BM25 search, rank fusion
      bm25.py fusion.py searcher.py
  rag/                      prompts + history-aware retrieval and answer chain (Groq)
      prompts.py chain.py
  chat/                     per-user sessions on top of the chain
      session.py
  evaluation/               gold cases, scoring, LLM judges, reports
      cases.py scoring.py judges.py runner.py report.py cli.py

data/raw_pdfs/              the source acts (PDF)
eval_results/               saved evaluation reports (JSON)
docs/                       report, presentation, diagrams
```

Dependencies point downward: `config`/`acts` ← `ingestion`, `retrieval` ← `rag` ← `chat`;
`evaluation` uses `retrieval` and `rag`. Change a setting in `config.py`, not in the modules.

## Retrieval modes

Set with `RETRIEVAL_MODE` (env var or `.env`) or `--mode` in the evaluator:

| Mode | What it does |
|---|---|
| `hybrid` (default) | vector search + BM25 keyword search, merged with reciprocal-rank fusion |
| `vector` | embeddings only (the original behaviour) |

`hybrid` is the default because it scored best on the evaluation set (section hit 0.86 vs 0.64
for vector). Cross-encoder rerankers (MiniLM-L6/L12, bge-reranker-base) were tried and removed:
none beat it at finding the right section, and they added 1–6 s per query on CPU.

## Notes

- **Keep the embedding model consistent.** The index and every query must use the same model
  (`EMBEDDING_MODEL_NAME` in `config.py`, used by both sides). Chroma stores vectors, not the model
  that made them; a mismatch silently returns irrelevant results. Changing the model means rebuilding.
- **Chunks carry a header** (`[Act — Section N (Title)]`) so the act and section are embedded,
  keyword-searchable, and visible to the LLM. "Definitions" sections are split per defined term.
- **Swapping the Groq model:** edit `LLM_MODEL` in `config.py` (e.g. `llama-3.3-70b-versatile`).
