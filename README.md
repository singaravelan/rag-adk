# RAG Agent with Google ADK + Ollama + ChromaDB

A local Retrieval-Augmented Generation (RAG) agent built with [Google ADK](https://google.github.io/adk-docs/) that answers questions from your own PDF documents — entirely offline, no API keys required.

## How It Works

1. **Ingest** — PDFs in `local_rag_adk/docs/` are parsed with `pypdf` and split into overlapping text chunks.
2. **Embed** — Each chunk is embedded using the `all-MiniLM-L6-v2` SentenceTransformer model (runs on CPU, ~80 MB, cached after first download).
3. **Store** — Vectors are persisted to a local ChromaDB collection so re-indexing is skipped on restarts.
4. **Query** — When a user asks a question, the agent calls `retrieve_context`, finds the top-3 most similar chunks, and includes page references in its answer.
5. **Answer** — [Ollama](https://ollama.com/) serves `llama3.1:8b` locally as the language model; the ADK handles the tool-call loop automatically.

## Architecture

```
local_rag_adk/
├── agent.py        # ADK root_agent definition (model, instructions, tools)
├── rag_tool.py     # PDF loading, chunking, ChromaDB indexing, retrieve_context tool
├── __init__.py     # Package entry point
└── docs/           # Place your PDF files here
```

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| [Ollama](https://ollama.com/) | Latest |
| llama3.1:8b (via Ollama) | — |

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/singaravelang/rag-adk.git
cd rag-adk
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install google-adk==2.0.0 chromadb==1.5.9 pypdf==6.12.0 sentence-transformers==5.5.1
```

### 4. Install and start Ollama

```bash
# Install from https://ollama.com/download, then:
ollama pull llama3.1:8b
ollama serve
```

### 5. Add your PDF documents

Copy your PDF files into `local_rag_adk/docs/`. The agent is pre-configured to read `document.pdf`. To use a different file, update `DOCS_PATH` in [local_rag_adk/rag_tool.py](local_rag_adk/rag_tool.py#L9):

```python
DOCS_PATH = os.path.join(os.path.dirname(__file__), "docs", "your_file.pdf")
```

### 6. Run the ADK web UI

```bash
adk web local_rag_adk
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## Usage

Once the UI is running:

1. Type any factual question related to your document, e.g.:
   - *"What is the main topic of this document?"*
   - *"Summarise the key points from page 5."*
   - *"What does the document say about planning?"*

2. The agent will call `retrieve_context` automatically, find the most relevant passages, and cite page numbers in its response.

### Forcing a re-index

If you replace or update your PDFs, trigger a fresh index rebuild:

```python
from local_rag_adk.rag_tool import build_index
build_index(force_rebuild=True)
```

Or delete the `chroma_store/` directory and restart the server — it will rebuild automatically.

## Configuration

| Setting | Location | Default |
|---|---|---|
| LLM model | `agent.py` line 8 | `ollama_chat/llama3.1:8b` |
| PDF source | `rag_tool.py` line 9 | `docs/document.pdf` |
| Chunk size (chars) | `rag_tool.py` line 19 | `200` |
| Chunk overlap | `rag_tool.py` line 19 | `40` |
| Top-k results | `rag_tool.py` line 101 | `3` |
| Embedding model | `rag_tool.py` line 14 | `all-MiniLM-L6-v2` |

## Troubleshooting

**Ollama connection refused** — Make sure `ollama serve` is running before launching `adk web`.

**Empty or garbled text from PDF** — Some scanned PDFs need OCR pre-processing. Try a tool like `ocrmypdf` before ingesting.

**Slow first startup** — The SentenceTransformer model (~80 MB) is downloaded and cached on first run. Subsequent starts are fast.

**Out of memory** — `llama3.1:8b` needs ~6 GB of RAM. Use `llama3.2:3b` as a lighter alternative by updating `agent.py`.

## License

MIT
