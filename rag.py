"""
====================================================================
Capstone Project: Tata Play Subscriber Retention & Support Copilot
====================================================================

rag.py  --  Retrieval-augmented policy assistant (Shared Module)
================================================================
Used by : PART-D/d4_rag_policy_assist_eval.py and (Later) PART-D/d5_retention_copilot.py.
Purpose : Chunk the Policy Files, Embed and Store them in ChromaDB (Cosine
          distance), Retrieve the Closest Chunks, and Answer Questions using
          only the Retrieved Context.
Reads   : data/policies/*.txt
Writes  : Nothing
Note    : Run from the Project Root (Scripts chdir there) so the relative
          path data/policies works.
"""


import os
import sys
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

import llm_client


# ======================================================================
# 1. BASIC CONFIGURATION
# ======================================================================
POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."

GROUNDED_SYSTEM = (
    "POLICY ASSISTANT. You answer questions about company policy. "
    "Answer using only the context below. If the context does not contain the answer, "
    "say you do not have enough information."
)
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."

_STATE = {"client": None, "embedder": None, "embedder_name": None, "default": None}


# ======================================================================
# 2. CHUNKING
# ======================================================================
def chunk_text(text, size=400, overlap=60):
    """Cut text into overlapping Chunks.

    Chunks start at positions 0, Size-overlap, 2*(size-overlap), ... and each
    is text[start:start+size]. A Start Position is used only while
    start + overlap < len(text), so no Chunk consists only of text already
    covered by the previous Chunk.

    Args:
        text: The Full text of One Policy file.
        size: Characters per Chunk (default 400).
        overlap: Characters shared with the previous Chunk (Default 60).

    Returns:
        A List of Chunk Strings.
    """

    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policy_texts():
    """Read every policy file and return {file_name: full_text}, sorted by name."""
    
    folder = Path(POLICY_DIR)
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.txt"))}


def load_policy_chunks(size=400, overlap=60):
    """Chunk all policy files.

    Args:
        size, overlap: passed to chunk_text().

    Returns:
        A List of Dicts with keys id, source (file name), chunk (number) and text.
    """
    rows = []
    for name, text in load_policy_texts().items():
        for i, piece in enumerate(chunk_text(text, size, overlap)):
            rows.append({"id": f"{name}-{i}", "source": name, "chunk": i, "text": piece})
    return rows


# ======================================================================
# 3. EMBEDDINGS AND VECTOR STORE
# ======================================================================
def get_embedding_function():
    """Return (embedding_function, name). Loaded once and Cached.

    Tries SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2") first. If
    PyTorch is missing or blocked, falls back to Chroma's built-in
    ONNXMiniLM_L6_V2, which runs the same model without PyTorch. Set the
    environment variable EMBEDDER=onnx to force the ONNX version.
    """
    
    if _STATE["embedder"] is None:
        if os.environ.get("EMBEDDER", "").strip().lower() != "onnx":
            try:
                _STATE["embedder"] = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name="all-MiniLM-L6-v2")
                _STATE["embedder_name"] = "SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')"
            except Exception as err:
                print("[RAG] Sentence-Transformers Unavailable. "
                      f"({str(err)[:80]}); So using Chroma's ONNXMiniLM_L6_V2 instead.")
        if _STATE["embedder"] is None:
            _STATE["embedder"] = embedding_functions.ONNXMiniLM_L6_V2()
            _STATE["embedder_name"] = "ONNXMiniLM_L6_V2 (Chroma built-in, Same Model)"
    return _STATE["embedder"], _STATE["embedder_name"]


def _get_client():
    """Return the in-memory ChromaDB Client (Created once)."""

    if _STATE["client"] is None:
        _STATE["client"] = chromadb.Client()
    return _STATE["client"]


def build_collection(size=400, overlap=60):
    """Chunk, Embed and Store all Policy Files in a New in-memory Collection.

    Cosine distance is set explicitly (Chroma's default can be squared L2).
    Chunk ids are Unique ("<file>-<n>") and the Metadata is {source, chunk}.

    Args:
        size, overlap: Chunking Parameters.

    Returns:
        The ChromaDB Collection.
    """

    client = _get_client()
    embedder, _ = get_embedding_function()
    name = f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)                    # allow rebuilding in one run
    except Exception:
        pass
    try:
        collection = client.create_collection(
            name=name, embedding_function=embedder,
            configuration={"hnsw": {"space": "cosine"}})
    except Exception:                                      # older/newer API spelling
        collection = client.create_collection(
            name=name, embedding_function=embedder,
            metadata={"hnsw:space": "cosine"})

    rows = load_policy_chunks(size, overlap)
    collection.add(ids=[r["id"] for r in rows],
                   documents=[r["text"] for r in rows],
                   metadatas=[{"source": r["source"], "chunk": r["chunk"]} for r in rows])
    return collection


def default_collection():
    """Return the Standard 400/60 Collection, Built once and Cached."""

    if _STATE["default"] is None:
        _STATE["default"] = build_collection(400, 60)
    return _STATE["default"]


# ======================================================================
# 4. RETRIEVAL
# ======================================================================
def retrieve(query, k=3, collection=None):
    """Return the K Chunks closest in meaning to the Query.

    Args:
        query: The Question or Search text.
        k: How many Chunks to return (default 3).
        collection: A ChromaDB Collection (Default: The standard 400/60 one).

    Returns:
        A List of Dicts with Source, Similarity (= 1 - cosine distance) and Text,
        best match First.
    """

    collection = collection or default_collection()
    res = collection.query(query_texts=[query], n_results=k)
    return [{"source": meta["source"], "similarity": 1.0 - dist, "text": doc}
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0],
                                       res["distances"][0])]


# ======================================================================
# 5. ANSWERING
# ======================================================================
def format_context(chunks):
    """Join Chunks as '[file name]' on its Own Line, then the Text, Separated by Blank Lines."""

    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)


def answer(question, threshold, grounded=True, collection=None):
    """Answer a Policy Question.

    Grounded Mode:
      - If the best Similarity is below the Threshold, return the exact
        fallback sentence WITHOUT calling the model;
      - Otherwise send a POLICY ASSISTANT System message and a User message
        "CONTEXT:\\n<chunks>\\nQUESTION:\\n<question>" and return the reply.
    Ungrounded Mode: No Retrieval and no Threshold; The model gets only the
    plain system prompt and the question.

    Args:
        question: The User's question.
        threshold: Minimum top-1 Similarity needed to answer.
        grounded: True for the Grounded Prompt, False for the Ungrounded one.
        collection: A ChromaDB Collection (Default: The standard 400/60 one).

    Returns:
        A Dict with Answer, Sources (List of File Names) and top_similarity.
    """
    
    if not grounded:
        reply = llm_client.call_llm([
            {"role": "system", "content": UNGROUNDED_SYSTEM},
            {"role": "user", "content": question}])
        return {"answer": reply, "sources": [], "top_similarity": None}

    chunks = retrieve(question, k=3, collection=collection)
    top = chunks[0]["similarity"]
    sources = [c["source"] for c in chunks]
    if top < threshold:
        return {"answer": FALLBACK, "sources": sources, "top_similarity": top}

    user = f"CONTEXT:\n{format_context(chunks)}\nQUESTION:\n{question}"
    reply = llm_client.call_llm([
        {"role": "system", "content": GROUNDED_SYSTEM},
        {"role": "user", "content": user}])
    return {"answer": reply, "sources": sources, "top_similarity": top}