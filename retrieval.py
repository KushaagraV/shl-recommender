"""
retrieval.py — FAISS-backed SHL catalog search
================================================
Loads the FAISS index and metadata once at startup (singleton pattern).
Exposes a single public function:  search(query, k, filters) → list[dict]
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# ── Paths (resolved relative to this file) ───────────────────────────────────
_HERE = Path(__file__).parent
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", str(_HERE / "shl_index.faiss"))
METADATA_PATH    = os.getenv("METADATA_PATH",    str(_HERE / "shl_metadata.json"))
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL",  "sentence-transformers/all-MiniLM-L6-v2")


# ── Singleton loader ──────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_resources() -> tuple:
    """
    Load and cache the FAISS index, metadata list, and embedding model.
    Called once on first use; subsequent calls return cached objects instantly.
    """
    import faiss
    from sentence_transformers import SentenceTransformer

    log.info("Loading FAISS index from %s …", FAISS_INDEX_PATH)
    index = faiss.read_index(FAISS_INDEX_PATH)
    log.info("  Index: %d vectors, dim=%d", index.ntotal, index.d)

    log.info("Loading metadata from %s …", METADATA_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as fh:
        metadata: list[dict] = json.load(fh)
    log.info("  Metadata: %d records", len(metadata))

    log.info("Loading embedding model '%s' …", EMBEDDING_MODEL)
    model = SentenceTransformer(EMBEDDING_MODEL)
    log.info("  Model loaded.")

    return index, metadata, model


# ── Public API ────────────────────────────────────────────────────────────────

def search(
    query: str,
    k: int = 10,
    require_types: list[str] | None = None,
    require_remote: bool | None = None,
) -> list[dict[str, Any]]:
    """
    Semantic search over the SHL catalog.

    Parameters
    ----------
    query
        Natural-language query (e.g. "personality test for leadership roles").
    k
        Maximum number of results to return (before filtering).
        We fetch 3× internally to leave room for post-filtering.
    require_types
        If provided, only return items whose ``test_types`` list contains
        ALL of the specified codes (e.g. ["K"] for Knowledge-only items).
    require_remote
        If True, only return items where remote_testing is True.

    Returns
    -------
    list[dict]
        List of metadata dicts from shl_metadata.json, with an added
        ``score`` key (cosine similarity, higher = more relevant).
        Sorted descending by score.  At most ``k`` items.
    """
    index, metadata, model = _load_resources()

    # Encode query
    qvec = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    # Retrieve more candidates so filtering doesn't leave us short
    fetch_k = min(k * 4, index.ntotal)
    scores, ids = index.search(qvec, fetch_k)

    results: list[dict] = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        entry = dict(metadata[idx])
        entry["score"] = float(score)

        # ── Post-filters ─────────────────────────────────────────────────
        if require_types:
            item_types = entry.get("test_types", [])
            if not all(t in item_types for t in require_types):
                continue

        if require_remote is True and not entry.get("remote_testing", False):
            continue

        results.append(entry)
        if len(results) >= k:
            break

    return results


def get_all_items() -> list[dict[str, Any]]:
    """Return every item in the catalog (for exact-match lookups)."""
    _, metadata, _ = _load_resources()
    return metadata


def warm_up() -> None:
    """Pre-load all resources at server startup to avoid cold-start latency."""
    _load_resources()
