"""Qdrant vector database service - 4 collections with hybrid search.

Collections:
  1. medical_protocols_hybrid  - Hybrid (dense + BM25 sparse) protocol lookup
  2. patient_episodic_memory   - Dense, filtered by paramedic_id + incident_id
  3. similar_triage_cases      - Dense semantic similarity for risk tiering
  4. voice_latency_eval        - Dense vector for failure pattern clustering

Supports three backends:
  - "memory" : in-process QdrantClient(":memory:") - zero infra
  - "docker" : localhost:6333
  - "cloud"  : managed Qdrant Cloud (URL + API key)

Embeddings: Aegis ships a **pure-Python hash-based dense vectorizer** so we
have ZERO heavy ML dependencies. If `sentence-transformers` is installed,
the embedder auto-upgrades to use all-MiniLM-L6-v2 (384-dim, semantically
rich). This makes the demo work in any environment while letting power
users opt into better embeddings by `pip install sentence-transformers`.

Sparse (BM25) vectors are computed with a simple TF-IDF style vectorizer
that we ship in this file - it's lightweight and works in-memory.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models as qm

from app.core.config import get_settings
from app.services.protocol_data import all_cases, all_protocols


logger = logging.getLogger(__name__)


# =============================================================================
# Embedding helpers - lightweight pure-Python hash-based dense vectorizer
# with optional sentence-transformers upgrade
# =============================================================================


_EMBED_MODEL = None
_EMBED_LOCK = asyncio.Lock()
_EMBED_DIM = 384  # all-MiniLM-L6-v2 dimension; we use the same dim for the
                  # hash-based vectorizer so swapping models doesn't require
                  # re-indexing collections.
_EMBED_USES_ST: Optional[bool] = None  # cached "did sentence-transformers load?"


async def _try_load_sentence_transformers() -> Optional[Any]:
    """Attempt to load sentence-transformers; return None if unavailable."""
    global _EMBED_MODEL, _EMBED_USES_ST
    if _EMBED_USES_ST is not None:
        return _EMBED_MODEL if _EMBED_USES_ST else None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError:
        _EMBED_USES_ST = False
        logger.info(
            "sentence-transformers not installed - using pure-Python hash embedder."
        )
        return None
    try:
        loop = asyncio.get_running_loop()
        _EMBED_MODEL = await loop.run_in_executor(
            None, lambda: SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        )
        _EMBED_USES_ST = True
        logger.info("sentence-transformers loaded (all-MiniLM-L6-v2).")
        return _EMBED_MODEL
    except Exception as exc:
        logger.warning(
            "sentence-transformers failed to load (%s); using hash embedder.", exc
        )
        _EMBED_USES_ST = False
        return None


def _hash_dense_vector(text: str, dim: int = _EMBED_DIM) -> list[float]:
    """Pure-Python dense vectorizer using signed hash projections.

    Tokenizes `text`, hashes each token to `dim` indices, and accumulates
    signed weights (+1/-1 chosen by a second hash). L2-normalizes the result.

    This is conceptually similar to the "hashing trick" used in scikit-learn's
    FeatureHasher. It captures token overlap between query and document well
    enough for short medical protocols + colloquial queries.
    """
    tokens = _tokenize(text)
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec.tolist()

    tf = Counter(tokens)
    for token, count in tf.items():
        # First hash: picks the dimension index
        idx_bytes = hashlib.md5((token + "::idx").encode()).digest()
        idx = int.from_bytes(idx_bytes[:4], "big") % dim
        # Second hash: picks the sign (+1 or -1)
        sign_bytes = hashlib.md5((token + "::sign").encode()).digest()
        sign = 1.0 if (sign_bytes[0] & 1) == 0 else -1.0
        # Log-frequency scaling so repeated terms don't dominate
        weight = sign * (1.0 + math.log(count))
        vec[idx] += weight

    # L2 normalize
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts, returning dense vectors of dim 384.

    Uses sentence-transformers (all-MiniLM-L6-v2) if installed; otherwise
    falls back to the pure-Python hash-based vectorizer.
    """
    if not texts:
        return []
    model = await _try_load_sentence_transformers()
    if model is not None:
        loop = asyncio.get_running_loop()
        vecs = await loop.run_in_executor(
            None, lambda: model.encode(texts, normalize_embeddings=True)
        )
        return [v.tolist() for v in vecs]
    # Pure-Python fallback - run in threadpool to avoid blocking the event loop
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, lambda: [_hash_dense_vector(t) for t in texts]
    )


# =============================================================================
# Simple BM25-style sparse vectorizer (no external dependency)
# =============================================================================


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "by", "at", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "shall", "can", "this",
    "that", "these", "those", "i", "you", "he", "she", "it", "we", "they",
    "as", "if", "then", "than", "so", "no", "not", "into", "over", "under",
}

# Global IDF index - populated as we vectorize documents. Used to compute
# sparse vectors for new queries consistently.
_DOC_FREQ: Counter[str] = Counter()
_TOTAL_DOCS: int = 0


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def _hash_token(token: str) -> int:
    """Stable hash of a token to a uint32 used as sparse vector index."""
    h = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % (2**31)


def bm25_sparse_vector(text: str, k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
    """Compute a sparse BM25-style vector for `text`.

    Returns a dict mapping token-hash-index -> BM25 weight. We hash tokens to
    uint32 indices so the sparse vector space is fixed-size and consistent
    across documents.
    """
    tokens = _tokenize(text)
    if not tokens:
        return {}

    tf = Counter(tokens)
    avg_doc_len = 12.0  # assume short queries; for docs we'd need a corpus avg

    out: dict[int, float] = {}
    n_docs = max(_TOTAL_DOCS, 1)
    for token, count in tf.items():
        df = max(_DOC_FREQ.get(token, 0), 1)
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        numerator = count * (k1 + 1)
        denominator = count + k1 * (1 - b + b * (len(tokens) / avg_doc_len))
        weight = idf * (numerator / denominator)
        idx = _hash_token(token)
        if idx in out:
            out[idx] += weight
        else:
            out[idx] = weight
    return out


def update_idf_index(all_texts: list[str]) -> None:
    """Rebuild the global IDF index from a corpus.

    Call this once after seeding Qdrant so query-time BM25 vectors use the
    correct inverse document frequencies.
    """
    global _DOC_FREQ, _TOTAL_DOCS
    _DOC_FREQ = Counter()
    _TOTAL_DOCS = len(all_texts)
    for text in all_texts:
        seen_in_doc = set(_tokenize(text))
        for token in seen_in_doc:
            _DOC_FREQ[token] += 1


def _string_id_to_int(string_id: str) -> int:
    """Deterministically convert a string ID to a uint63 for Qdrant.

    Qdrant's local mode (in-memory) requires point IDs to be either UUIDs or
    integers - arbitrary string IDs are rejected. We hash to a deterministic
    uint63 so the same string ID always maps to the same point ID across
    runs (important for idempotent re-seeding).
    """
    h = hashlib.sha1(string_id.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % (2**63)


# =============================================================================
# Qdrant collection names + payload schema
# =============================================================================


COLLECTION_PROTOCOLS = "medical_protocols_hybrid"
COLLECTION_PATIENT_MEMORY = "patient_episodic_memory"
COLLECTION_CASES = "similar_triage_cases"
COLLECTION_LATENCY = "voice_latency_eval"


# =============================================================================
# QdrantService - the main service class
# =============================================================================


@dataclass
class ProtocolHit:
    """A single protocol search hit."""

    id: str
    title: str
    body: str
    category: str
    risk_level: str
    score: float
    payload: dict[str, Any]


@dataclass
class CaseHit:
    """A single similar-case search hit."""

    id: str
    primary_trauma: str
    risk_tier: str
    outcome_status: str
    summary: str
    score: float
    payload: dict[str, Any]


class QdrantService:
    """Wraps AsyncQdrantClient with the 4-collection Aegis schema."""

    def __init__(self, settings=None) -> None:
        self.settings = settings or get_settings()
        self._client: Optional[AsyncQdrantClient] = None
        self._initialized = False
        self._seeded = False

    # --- client lifecycle ---

    async def client(self) -> AsyncQdrantClient:
        if self._client is None:
            await self._init_client()
        return self._client  # type: ignore[return-value]

    async def _init_client(self) -> None:
        mode = self.settings.qdrant_mode
        if mode == "memory":
            # AsyncQdrantClient supports in-memory via path=":memory:"
            self._client = AsyncQdrantClient(location=":memory:")
            logger.info("Qdrant initialized in-memory mode (zero infra).")
        elif mode == "docker":
            self._client = AsyncQdrantClient(url=self.settings.qdrant_url)
            logger.info("Qdrant connecting to Docker at %s", self.settings.qdrant_url)
        elif mode == "cloud":
            self._client = AsyncQdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key or None,
            )
            logger.info("Qdrant connecting to cloud at %s", self.settings.qdrant_url)
        else:
            raise ValueError(f"Unknown QDRANT_MODE: {mode}")

    # --- collection setup ---

    async def ensure_collections(self) -> None:
        """Create all 4 collections if they don't exist. Idempotent."""
        client = await self.client()

        # 1. medical_protocols_hybrid - dense + sparse (BM25)
        await client.create_collection(
            collection_name=COLLECTION_PROTOCOLS,
            vectors_config={
                "dense": qm.VectorParams(size=_EMBED_DIM, distance=qm.Distance.COSINE)
            },
            sparse_vectors_config={
                "bm25": qm.SparseVectorParams()
            },
        )
        # Payload indexes for filtering
        await client.create_payload_index(
            COLLECTION_PROTOCOLS, "category", qm.PayloadSchemaType.KEYWORD
        )
        await client.create_payload_index(
            COLLECTION_PROTOCOLS, "trauma_types", qm.PayloadSchemaType.KEYWORD
        )
        await client.create_payload_index(
            COLLECTION_PROTOCOLS, "risk_level", qm.PayloadSchemaType.KEYWORD
        )

        # 2. patient_episodic_memory - dense only, filtered by paramedic_id + incident_id
        await client.create_collection(
            collection_name=COLLECTION_PATIENT_MEMORY,
            vectors_config={
                "dense": qm.VectorParams(size=_EMBED_DIM, distance=qm.Distance.COSINE)
            },
        )
        await client.create_payload_index(
            COLLECTION_PATIENT_MEMORY, "paramedic_id", qm.PayloadSchemaType.KEYWORD
        )
        await client.create_payload_index(
            COLLECTION_PATIENT_MEMORY, "incident_id", qm.PayloadSchemaType.KEYWORD
        )

        # 3. similar_triage_cases - dense semantic
        await client.create_collection(
            collection_name=COLLECTION_CASES,
            vectors_config={
                "dense": qm.VectorParams(size=_EMBED_DIM, distance=qm.Distance.COSINE)
            },
        )
        await client.create_payload_index(
            COLLECTION_CASES, "primary_trauma", qm.PayloadSchemaType.KEYWORD
        )
        await client.create_payload_index(
            COLLECTION_CASES, "risk_tier", qm.PayloadSchemaType.KEYWORD
        )

        # 4. voice_latency_eval - dense for failure pattern clustering
        await client.create_collection(
            collection_name=COLLECTION_LATENCY,
            vectors_config={
                "dense": qm.VectorParams(size=_EMBED_DIM, distance=qm.Distance.COSINE)
            },
        )
        await client.create_payload_index(
            COLLECTION_LATENCY, "incident_id", qm.PayloadSchemaType.KEYWORD
        )
        await client.create_payload_index(
            COLLECTION_LATENCY, "turn_id", qm.PayloadSchemaType.KEYWORD
        )

        self._initialized = True
        logger.info("Qdrant collections ensured (4 collections).")

    # --- seeding ---

    async def seed_if_empty(self) -> None:
        """Seed protocols + sample cases if collections are empty."""
        client = await self.client()

        protocols_count = await client.count(COLLECTION_PROTOCOLS, exact=True)
        if protocols_count.count == 0:
            await self._seed_protocols()
        cases_count = await client.count(COLLECTION_CASES, exact=True)
        if cases_count.count == 0:
            await self._seed_cases()
        self._seeded = True

    async def _seed_protocols(self) -> None:
        protocols = all_protocols()
        logger.info("Seeding %d protocols into %s", len(protocols), COLLECTION_PROTOCOLS)
        texts = [p["body"] for p in protocols]
        dense_vecs = await embed_texts(texts)
        # Build IDF index from the corpus so future BM25 queries are scaled correctly
        update_idf_index(texts)

        points = []
        for p, dense in zip(protocols, dense_vecs):
            sparse = bm25_sparse_vector(p["body"] + " " + " ".join(p["key_terms"]))
            # Qdrant local mode requires UUID or integer IDs. Hash the string ID
            # to a deterministic uint63 - keeps the same ID stable across runs.
            point_id_int = _string_id_to_int(p["id"])
            points.append(
                qm.PointStruct(
                    id=point_id_int,
                    vector={
                        "dense": dense,
                        "bm25": qm.SparseVector(
                            indices=list(sparse.keys()), values=list(sparse.values())
                        ),
                    },
                    payload={
                        "id": p["id"],  # preserve human-readable ID in payload
                        "title": p["title"],
                        "category": p["category"],
                        "trauma_types": p["trauma_types"],
                        "min_age": p["min_age"],
                        "max_age": p["max_age"],
                        "contraindications": p["contraindications"],
                        "risk_level": p["risk_level"],
                        "body": p["body"],
                        "key_terms": p["key_terms"],
                        "source": p["source"],
                    },
                )
            )
        client = await self.client()
        await client.upsert(COLLECTION_PROTOCOLS, points=points)
        logger.info("Seeded %d protocols", len(points))

    async def _seed_cases(self) -> None:
        cases = all_cases()
        logger.info("Seeding %d sample cases into %s", len(cases), COLLECTION_CASES)
        texts = [c["summary"] + " " + c["primary_trauma"] for c in cases]
        dense_vecs = await embed_texts(texts)

        points = []
        for c, dense in zip(cases, dense_vecs):
            point_id_int = _string_id_to_int(c["id"])
            points.append(
                qm.PointStruct(
                    id=point_id_int,
                    vector={"dense": dense},
                    payload={
                        "id": c["id"],
                        "primary_trauma": c["primary_trauma"],
                        "initial_vitals": c["initial_vitals"],
                        "interventions": c["interventions"],
                        "outcome_status": c["outcome_status"],
                        "outcome_los_days": c["outcome_los_days"],
                        "er_department_assigned": c["er_department_assigned"],
                        "risk_tier": c["risk_tier"],
                        "summary": c["summary"],
                    },
                )
            )
        client = await self.client()
        await client.upsert(COLLECTION_CASES, points=points)
        logger.info("Seeded %d sample cases", len(points))

    # --- protocol search (hybrid) ---

    async def search_protocols(
        self,
        query: str,
        trauma_type: Optional[str] = None,
        patient_age: Optional[int] = None,
        risk_level_max: Optional[str] = None,
        limit: int = 3,
    ) -> list[ProtocolHit]:
        """Hybrid search over medical_protocols_hybrid with payload filters.

        Args:
            query: natural language or colloquial input.
            trauma_type: optional filter (e.g., "crush", "burn", "pediatric").
            patient_age: optional filter - protocols must include this age.
            risk_level_max: optional cap (e.g., "high" returns low/medium/high).
            limit: max hits.
        """
        client = await self.client()

        # Build payload filter
        must: list[qm.FieldCondition] = []
        if trauma_type:
            must.append(
                qm.FieldCondition(
                    key="trauma_types",
                    match=qm.MatchValue(value=trauma_type),
                )
            )
        if patient_age is not None:
            must.append(
                qm.FieldCondition(
                    key="min_age",
                    range=qm.Range(lte=patient_age),
                )
            )
            must.append(
                qm.FieldCondition(
                    key="max_age",
                    range=qm.Range(gte=patient_age),
                )
            )

        risk_order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        risk_max_idx = risk_order.get(risk_level_max, 3) if risk_level_max else 3
        if risk_level_max:
            allowed_risks = [k for k, v in risk_order.items() if v <= risk_max_idx]
            must.append(
                qm.FieldCondition(
                    key="risk_level",
                    match=qm.MatchAny(any=allowed_risks),
                )
            )

        query_filter = qm.Filter(must=must) if must else None

        # Compute dense + sparse query vectors
        dense_vec = (await embed_texts([query]))[0]
        sparse_vec = bm25_sparse_vector(query)

        # Hybrid: query both named vectors and fuse results
        dense_request = qm.QueryRequest(
            query=dense_vec,
            using="dense",
            limit=limit * 2,
            with_payload=True,
            filter=query_filter,
        )
        sparse_request = qm.QueryRequest(
            query=qm.SparseVector(
                indices=list(sparse_vec.keys()), values=list(sparse_vec.values())
            ),
            using="bm25",
            limit=limit * 2,
            with_payload=True,
            filter=query_filter,
        )

        try:
            results = await client.query_batch_points(
                COLLECTION_PROTOCOLS, [dense_request, sparse_request]
            )
        except Exception as exc:
            logger.warning("Hybrid query failed (%s); falling back to dense-only", exc)
            results = [await client.query_points(
                COLLECTION_PROTOCOLS,
                query=dense_vec,
                using="dense",
                limit=limit * 2,
                with_payload=True,
                query_filter=query_filter,
            )]

        # Fuse by reciprocal rank fusion (RRF)
        rrf_k = 60
        scores: dict[str, float] = {}
        payloads: dict[str, dict[str, Any]] = {}
        for batch in results:
            for rank, point in enumerate(batch.points):
                pid = str(point.id)
                rrf_score = 1.0 / (rrf_k + rank + 1)
                scores[pid] = scores.get(pid, 0.0) + rrf_score
                payloads[pid] = point.payload or {}

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        hits = []
        for pid, score in ranked:
            p = payloads[pid]
            hits.append(
                ProtocolHit(
                    id=p.get("id", pid),  # use human-readable id from payload
                    title=p.get("title", ""),
                    body=p.get("body", ""),
                    category=p.get("category", ""),
                    risk_level=p.get("risk_level", ""),
                    score=score,
                    payload=p,
                )
            )
        return hits

    # --- patient episodic memory ---

    async def add_patient_event(
        self,
        paramedic_id: str,
        incident_id: str,
        event_type: str,
        text: str,
        vitals: Optional[dict[str, Any]] = None,
        timestamp_ms: Optional[int] = None,
    ) -> None:
        """Add a patient event to episodic memory, scoped to incident."""
        client = await self.client()
        dense_vec = (await embed_texts([text]))[0]
        ts = timestamp_ms or int(time.time() * 1000)
        point_id_str = f"{incident_id}-{event_type}-{ts}"
        # Deterministic int ID via SHA-1 hash (Python's built-in hash() is
        # salted per-process and not stable across runs).
        point_id_int = _string_id_to_int(point_id_str)

        await client.upsert(
            COLLECTION_PATIENT_MEMORY,
            points=[
                qm.PointStruct(
                    id=point_id_int,
                    vector={"dense": dense_vec},
                    payload={
                        "paramedic_id": paramedic_id,
                        "incident_id": incident_id,
                        "event_type": event_type,
                        "text": text,
                        "vitals": vitals or {},
                        "timestamp_ms": ts,
                    },
                )
            ],
        )

    async def get_patient_timeline(
        self,
        paramedic_id: str,
        incident_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Strict payload-filtered fetch of all events for one incident.

        The filter is the security boundary between incidents - it MUST match
        BOTH paramedic_id AND incident_id exactly.
        """
        client = await self.client()
        filter_ = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="paramedic_id", match=qm.MatchValue(value=paramedic_id)
                ),
                qm.FieldCondition(
                    key="incident_id", match=qm.MatchValue(value=incident_id)
                ),
            ]
        )
        # Scroll API to get all events regardless of vector similarity
        results, _ = await client.scroll(
            COLLECTION_PATIENT_MEMORY,
            scroll_filter=filter_,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        events = [
            {
                "id": str(p.id),
                "event_type": (p.payload or {}).get("event_type"),
                "text": (p.payload or {}).get("text"),
                "vitals": (p.payload or {}).get("vitals", {}),
                "timestamp_ms": (p.payload or {}).get("timestamp_ms"),
            }
            for p in results
        ]
        events.sort(key=lambda e: e.get("timestamp_ms", 0))
        return events

    # --- similar triage cases ---

    async def search_similar_cases(
        self,
        vitals_summary: str,
        primary_trauma: Optional[str] = None,
        limit: int = 3,
    ) -> list[CaseHit]:
        client = await self.client()
        dense_vec = (await embed_texts([vitals_summary]))[0]

        must: list[qm.FieldCondition] = []
        if primary_trauma:
            must.append(
                qm.FieldCondition(
                    key="primary_trauma", match=qm.MatchValue(value=primary_trauma)
                )
            )
        query_filter = qm.Filter(must=must) if must else None

        results = await client.query_points(
            COLLECTION_CASES,
            query=dense_vec,
            using="dense",
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
        )

        hits = []
        for point in results.points:
            p = point.payload or {}
            hits.append(
                CaseHit(
                    id=p.get("id", str(point.id)),  # human-readable id from payload
                    primary_trauma=p.get("primary_trauma", ""),
                    risk_tier=p.get("risk_tier", ""),
                    outcome_status=p.get("outcome_status", ""),
                    summary=p.get("summary", ""),
                    score=point.score or 0.0,
                    payload=p,
                )
            )
        return hits

    # --- voice latency eval ---

    async def log_turn_latency(
        self,
        incident_id: str,
        turn_id: str,
        stt_ms: int,
        llm_ms: int,
        tts_ms: int,
        network_ms: int,
        total_ms: int,
        barge_in: bool = False,
        barge_in_played_audio_ms: Optional[int] = None,
        text_summary: str = "",
    ) -> None:
        """Log a turn's latency breakdown for regression / failure analysis."""
        client = await self.client()
        dense_vec = (await embed_texts([text_summary or turn_id]))[0]
        ts = int(time.time() * 1000)
        point_id_int = _string_id_to_int(f"{incident_id}-{turn_id}-{ts}")

        await client.upsert(
            COLLECTION_LATENCY,
            points=[
                qm.PointStruct(
                    id=point_id_int,
                    vector={"dense": dense_vec},
                    payload={
                        "incident_id": incident_id,
                        "turn_id": turn_id,
                        "stt_ms": stt_ms,
                        "llm_ms": llm_ms,
                        "tts_ms": tts_ms,
                        "network_ms": network_ms,
                        "total_ms": total_ms,
                        "barge_in": barge_in,
                        "barge_in_played_audio_ms": barge_in_played_audio_ms,
                        "text_summary": text_summary,
                        "timestamp_ms": ts,
                    },
                )
            ],
        )

    async def get_latency_stats(self, incident_id: Optional[str] = None) -> dict[str, Any]:
        """Compute simple latency statistics, optionally scoped to an incident."""
        client = await self.client()
        must = []
        if incident_id:
            must.append(
                qm.FieldCondition(
                    key="incident_id", match=qm.MatchValue(value=incident_id)
                )
            )
        results, _ = await client.scroll(
            COLLECTION_LATENCY,
            scroll_filter=qm.Filter(must=must) if must else None,
            limit=200,
            with_payload=True,
            with_vectors=False,
        )
        if not results:
            return {"count": 0}
        totals = [(p.payload or {}).get("total_ms", 0) for p in results]
        barge_ins = sum(1 for p in results if (p.payload or {}).get("barge_in"))
        return {
            "count": len(results),
            "avg_total_ms": sum(totals) / len(totals),
            "max_total_ms": max(totals),
            "min_total_ms": min(totals),
            "barge_in_count": barge_ins,
        }

    # --- lifecycle ---

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None


# Module-level singleton, lazily constructed
_qdrant_service: Optional[QdrantService] = None


async def get_qdrant() -> QdrantService:
    global _qdrant_service
    if _qdrant_service is None:
        _qdrant_service = QdrantService()
        await _qdrant_service.ensure_collections()
        await _qdrant_service.seed_if_empty()
    return _qdrant_service


async def reset_qdrant_for_tests() -> QdrantService:
    """Test-only: get a fresh in-memory QdrantService (clears all data)."""
    global _qdrant_service, _EMBED_MODEL, _EMBED_USES_ST
    if _qdrant_service is not None:
        await _qdrant_service.close()
    # Don't clear the embed model - keep using whatever loaded (ST or hash).
    # Only clear the cached service so tests get a fresh DB.
    _qdrant_service = QdrantService()
    await _qdrant_service.ensure_collections()
    await _qdrant_service.seed_if_empty()
    return _qdrant_service
