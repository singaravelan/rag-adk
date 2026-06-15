import os

import chromadb  # fix: was imported at line 49, after it was used at line 14
import pypdf  # fix: PDFs are binary; plain open() only works for plain text
from chromadb.utils import embedding_functions

# fix: DOCS_PATH was never defined — resolved relative to this file so it
# works regardless of where you run `adk web` from
DOCS_PATH = os.path.join(os.path.dirname(__file__), "docs", "document.pdf")

# SentenceTransformer runs entirely on your CPU — no API key, no network call
# after the first download (~80 MB, cached by HuggingFace in ~/.cache).
# ChromaDB calls this automatically when you add or query documents.
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"  # 384-dim vectors, fast on CPU
)


def _split_into_chunks(text, size=200, overlap=40):
    """Split text into overlapping character chunks."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap  # overlap keeps context at page boundaries
    return chunks


def _load_and_chunk_docs(path):
    # fix: pypdf.PdfReader opens the binary PDF and exposes pages as .pages[i]
    # The original open(path) would read raw binary bytes, not readable text
    reader = pypdf.PdfReader(path)

    all_chunks, all_meta = [], []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""  # returns plain text for that page

        # fix: original code used regex for "--- DOCUMENT N: ---" markers that
        # don't exist in a PDF; page number is the natural boundary instead.
        # re.split produces N+1 sections for N matches, so zip(sections, titles)
        # silently dropped the last section — page iteration has no off-by-one.
        source = f"Page {i + 1}"

        for j, chunk in enumerate(_split_into_chunks(text)):
            all_chunks.append(chunk)
            all_meta.append({"source": source, "chunk_index": j})

    return all_chunks, all_meta


def build_index(force_rebuild=False):
    # PersistentClient saves the index to disk so embeddings survive restarts
    # anchor to this file's directory so the index is always found regardless
    # of which directory you run `adk web` from
    client = chromadb.PersistentClient(
        path=os.path.join(os.path.dirname(__file__), "chroma_store")
    )

    if force_rebuild:
        # wipe the old index so we start fresh on the next line
        client.delete_collection("my_docs")

    # get_or_create_collection is the chromadb 1.x API that atomically gets
    # the existing collection or creates it — replaces the manual
    # list → get / create branching that caused the Pylance type errors
    collection = client.get_or_create_collection("my_docs", embedding_function=embed_fn)  # type: ignore[arg-type]

    if collection.count() > 0 and not force_rebuild:
        # index already populated on disk — skip re-embedding (expensive)
        return collection

    chunks, meta = _load_and_chunk_docs(DOCS_PATH)
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    # add() calls embed_fn on every chunk and stores both the vectors and the
    # raw text — later query() only needs the query string, not pre-computed vectors
    collection.add(documents=chunks, metadatas=meta, ids=ids)

    print(f"Indexed {len(chunks)} chunks")
    return collection


# fix: the original code called client.create_collection() at module level
# before client was defined, crashing at import time.
# Calling build_index() here stores the ready collection so retrieve_context
# can use it — this runs once when the module is first imported.
collection = build_index()


def retrieve_context(query: str) -> str:
    """
    Search the knowledge base for passages relevant to `query`.
    Use this whenever the user asks a factual question.
    """
    # ChromaDB embeds the query with the same embed_fn, then finds the nearest
    # vectors using approximate nearest-neighbour (ANN) search
    results = collection.query(
        query_texts=[query],
        n_results=3  # top-3 most similar chunks
    )

    # chromadb types these as Optional — `or [[]]` guards against None so
    # Pylance is satisfied and the code won't crash on an empty collection
    docs  = (results["documents"]  or [[]])[0]
    metas = (results["metadatas"]  or [[]])[0]
    dists = (results["distances"]  or [[]])[0]

    output = []
    for doc, meta, dist in zip(docs, metas, dists):
        sim = round(1 - dist, 3)  # cosine distance → similarity (1 = identical)
        output.append(f"[{meta['source']}] (sim={sim})\n{doc}")

    return "\n\n".join(output)
