"""ChromaDB-backed candidate vector store for RAG."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings

import semantic

DB_DIR = Path("chroma_db")
DB_DIR.mkdir(exist_ok=True)

CANDIDATE_COLLECTION = "candidates"
CHUNK_COLLECTION = "resume_chunks"

_client = None


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(DB_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def _embed(texts: list[str]) -> list[list[float]]:
    """Use the same MiniLM model we already load for semantic matching."""
    model = semantic.get_model()
    return model.encode(texts, normalize_embeddings=True).tolist()


def _chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> list[str]:
    """Split resume into overlapping paragraph-sized chunks."""
    # Split on sentence-ish boundaries first
    sentences = re.split(r"(?<=[.!?\n\u2022])\s+", text)
    chunks, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) + 1 <= max_chars:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                chunks.append(buf)
            # start new chunk with overlap tail from previous
            tail = buf[-overlap:] if buf else ""
            buf = f"{tail} {s}".strip()
    if buf:
        chunks.append(buf)
    return [c for c in chunks if len(c) > 30]


def _candidate_id(name: str, resume_text: str) -> str:
    h = hashlib.sha1(resume_text.encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "anon"
    return f"{slug}_{h}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def add_candidate(
    name: str,
    resume_text: str,
    metadata: Optional[dict] = None,
) -> str:
    """Add or update a candidate in the vector store. Returns candidate_id."""
    client = get_client()
    cand_id = _candidate_id(name, resume_text)

    # 1. Candidate-level entry (whole document embedding for quick search)
    cand_col = client.get_or_create_collection(CANDIDATE_COLLECTION)
    doc_embed = _embed([resume_text[:6000]])[0]
    meta = {
        "name": name,
        "added": datetime.now().isoformat(timespec="seconds"),
        "chars": len(resume_text),
        **(metadata or {}),
    }
    # Chroma metadata must be str/int/float/bool — flatten
    meta = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
            for k, v in meta.items()}

    # Upsert (delete existing then add)
    try:
        cand_col.delete(ids=[cand_id])
    except Exception:
        pass
    cand_col.add(
        ids=[cand_id],
        embeddings=[doc_embed],
        documents=[resume_text[:6000]],
        metadatas=[meta],
    )

    # 2. Chunk-level entries (for evidence retrieval)
    chunk_col = client.get_or_create_collection(CHUNK_COLLECTION)
    chunks = _chunk_text(resume_text)
    if chunks:
        chunk_ids = [f"{cand_id}_c{i}" for i in range(len(chunks))]
        chunk_embeds = _embed(chunks)
        chunk_metas = [{"candidate_id": cand_id, "name": name, "chunk_idx": i}
                       for i in range(len(chunks))]
        # Clean any existing chunks
        try:
            chunk_col.delete(where={"candidate_id": cand_id})
        except Exception:
            pass
        chunk_col.add(
            ids=chunk_ids,
            embeddings=chunk_embeds,
            documents=chunks,
            metadatas=chunk_metas,
        )

    return cand_id


def search_candidates(query: str, k: int = 5) -> list[dict]:
    """Semantic search across all stored candidates."""
    client = get_client()
    try:
        col = client.get_collection(CANDIDATE_COLLECTION)
    except Exception:
        return []
    q_embed = _embed([query])[0]
    res = col.query(query_embeddings=[q_embed], n_results=k)

    out = []
    if not res or not res.get("ids") or not res["ids"][0]:
        return out
    for i, cid in enumerate(res["ids"][0]):
        meta = res["metadatas"][0][i] if res["metadatas"] else {}
        dist = res["distances"][0][i] if res.get("distances") else None
        similarity = (1 - dist) if dist is not None else None
        out.append({
            "candidate_id": cid,
            "name": meta.get("name", "Unknown"),
            "added": meta.get("added", ""),
            "similarity": round(similarity, 3) if similarity else None,
            "preview": (res["documents"][0][i][:250] + "…")
                       if res["documents"] else "",
        })
    return out


def retrieve_evidence(query: str, candidate_id: Optional[str] = None,
                      k: int = 4) -> list[dict]:
    """Retrieve top-k resume chunks matching a query.

    If candidate_id given, restrict to that candidate.
    """
    client = get_client()
    try:
        col = client.get_collection(CHUNK_COLLECTION)
    except Exception:
        return []
    q_embed = _embed([query])[0]
    kwargs = {"query_embeddings": [q_embed], "n_results": k}
    if candidate_id:
        kwargs["where"] = {"candidate_id": candidate_id}
    res = col.query(**kwargs)

    out = []
    if not res or not res.get("ids") or not res["ids"][0]:
        return out
    for i in range(len(res["ids"][0])):
        meta = res["metadatas"][0][i]
        dist = res["distances"][0][i] if res.get("distances") else None
        out.append({
            "candidate_id": meta.get("candidate_id"),
            "name": meta.get("name"),
            "chunk": res["documents"][0][i],
            "similarity": round(1 - dist, 3) if dist is not None else None,
        })
    return out


def list_candidates() -> list[dict]:
    client = get_client()
    try:
        col = client.get_collection(CANDIDATE_COLLECTION)
    except Exception:
        return []
    data = col.get()
    out = []
    for i, cid in enumerate(data.get("ids", [])):
        meta = data.get("metadatas", [])[i] if data.get("metadatas") and i < len(data.get("metadatas")) else {}
        out.append({
            "candidate_id": cid,
            "name": meta.get("name", "Unknown"),
            "added": meta.get("added", ""),
            "chars": meta.get("chars", 0),
        })
    return sorted(out, key=lambda x: x["added"], reverse=True)


def delete_candidate(candidate_id: str):
    client = get_client()
    for col_name in (CANDIDATE_COLLECTION, CHUNK_COLLECTION):
        try:
            col = client.get_collection(col_name)
            if col_name == CHUNK_COLLECTION:
                col.delete(where={"candidate_id": candidate_id})
            else:
                col.delete(ids=[candidate_id])
        except Exception:
            pass


def wipe_all():
    client = get_client()
    for col_name in (CANDIDATE_COLLECTION, CHUNK_COLLECTION):
        try:
            client.delete_collection(col_name)
        except Exception:
            pass


def count() -> int:
    client = get_client()
    try:
        return client.get_collection(CANDIDATE_COLLECTION).count()
    except Exception:
        return 0