"""Write and read sharded FAISS indexes plus chunk metadata.

Why FAISS HNSW: approximate nearest neighbor is fast at scale (more RAM than flat exact).
Why 2 shards now: same routing idea as a 10M-doc system (doc_id -> shard), just local files.
PQ/int8 comes later when memory dominates recall.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rag_pipeline.types import Chunk

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNKS_FILE = "chunks.json"
META_FILE = "meta.json"
SHARD_COUNT = 2
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 40
HNSW_EF_SEARCH = 64


def store_chunks(index_dir: Path, chunks: list[Chunk]) -> None:
    """Embed chunks and save them into two FAISS HNSW shards."""
    if not chunks:
        raise ValueError("no chunks to store")

    index_dir.mkdir(parents=True, exist_ok=True)
    _clear_old_index_files(index_dir)

    model = SentenceTransformer(EMBEDDING_MODEL)
    vectors = model.encode(
        [chunk.text for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=64,
    )
    embeddings = np.asarray(vectors, dtype=np.float32)
    dim = int(embeddings.shape[1])

    payload = [
        {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "file_name": chunk.file_name,
            "page": chunk.page,
            "text": chunk.text,
            "index": chunk.index,
            "kind": chunk.kind,
            "tags": list(chunk.tags),
            "shard": shard_for(chunk.document_id),
        }
        for chunk in chunks
    ]
    (index_dir / CHUNKS_FILE).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    shard_sizes: dict[int, int] = {}
    for shard in range(SHARD_COUNT):
        member_idxs = [i for i, chunk in enumerate(chunks) if shard_for(chunk.document_id) == shard]
        shard_dir = index_dir / f"shard_{shard}"
        if not member_idxs:
            continue
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_vectors = np.ascontiguousarray(embeddings[member_idxs])
        index = _build_hnsw(dim)
        index.add(shard_vectors)
        faiss.write_index(index, str(shard_dir / "index.faiss"))
        (shard_dir / "ids.json").write_text(
            json.dumps(member_idxs),
            encoding="utf-8",
        )
        shard_sizes[shard] = len(member_idxs)

    (index_dir / META_FILE).write_text(
        json.dumps(
            {
                "embedding_model": EMBEDDING_MODEL,
                "chunk_count": len(chunks),
                "embedding_dim": dim,
                "index_type": "IndexHNSWFlat",
                "metric": "inner_product",
                "shard_count": SHARD_COUNT,
                "shard_sizes": shard_sizes,
                # Trade-off note for later scale-up:
                # HNSW = fast recall, more memory. PQ/int8 ≈ 30x smaller, small recall loss.
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_chunks(index_dir: Path) -> list[Chunk]:
    """Load chunk metadata (text + citations). Vectors live in FAISS shards."""
    chunks_path = index_dir / CHUNKS_FILE
    if not chunks_path.exists():
        raise FileNotFoundError(f"index missing under {index_dir}; run ingest first")

    payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    return [
        Chunk(
            id=item["id"],
            document_id=item["document_id"],
            file_name=item["file_name"],
            page=item["page"],
            text=item["text"],
            index=item["index"],
            kind=item.get("kind", "text"),
            tags=tuple(item.get("tags") or ()),
        )
        for item in payload
    ]


def dense_search(
    index_dir: Path,
    query_vec: np.ndarray,
    chunk_count: int,
    top_k: int = 50,
) -> np.ndarray:
    """Search both shards and return a dense score per chunk (0 if not retrieved)."""
    scores = np.zeros(chunk_count, dtype=np.float32)
    query = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))

    for shard in range(SHARD_COUNT):
        shard_dir = index_dir / f"shard_{shard}"
        faiss_path = shard_dir / "index.faiss"
        ids_path = shard_dir / "ids.json"
        if not faiss_path.exists() or not ids_path.exists():
            continue

        index = faiss.read_index(str(faiss_path))
        index.hnsw.efSearch = HNSW_EF_SEARCH
        global_ids: list[int] = json.loads(ids_path.read_text(encoding="utf-8"))
        k = min(top_k, index.ntotal)
        if k <= 0:
            continue
        distances, indices = index.search(query, k)
        for score, local_id in zip(distances[0], indices[0]):
            if local_id < 0:
                continue
            global_idx = global_ids[int(local_id)]
            # Keep the best score if a chunk somehow appears twice.
            scores[global_idx] = max(scores[global_idx], float(score))
    return scores


def shard_for(doc_id: str) -> int:
    """Stable shard routing: hash(doc_id) % shard_count (simulates distributed layout)."""
    digest = hashlib.md5(doc_id.encode("utf-8")).hexdigest()
    return int(digest, 16) % SHARD_COUNT


def _build_hnsw(dim: int) -> faiss.IndexHNSWFlat:
    # Inner product + normalized vectors == cosine similarity.
    index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    return index


def _clear_old_index_files(index_dir: Path) -> None:
    """Drop previous numpy/FAISS artifacts so ingest is a clean rebuild."""
    legacy = index_dir / "embeddings.npy"
    if legacy.exists():
        legacy.unlink()
    for shard in range(SHARD_COUNT):
        shard_dir = index_dir / f"shard_{shard}"
        if not shard_dir.exists():
            continue
        for name in ("index.faiss", "ids.json"):
            path = shard_dir / name
            if path.exists():
                path.unlink()
