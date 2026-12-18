"""Retrieval over the help-centre corpus: index, dense, BM25, hybrid (RRF) and cross-encoder re-ranking.

Every document is indexed as the string "<doc_id>: <text>" for every retriever, because customers quote
policy identifiers and the identifier is part of what they search for.
"""
import json
import re
from pathlib import Path

import numpy as np

from app.backends import EMBED_DIM, get_cross_encoder, get_embedder

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
CHROMA_DIR = ROOT / "chroma_store"
COLLECTION = "help_center"
RRF_K = 60
TOP_K = 10
RETRIEVER_NAMES = ["dense", "bm25", "hybrid", "hybrid_rerank"]
BM25_TOKEN = re.compile(r"[a-z0-9]+")      # ZPOL-GC-04 -> zpol, gc, 04


def bm25_tokens(text: str) -> list[str]:
    return BM25_TOKEN.findall(text.lower())


def load_corpus() -> list[dict]:
    docs = json.load(open(CORPUS_PATH, encoding="utf-8"))
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]          # the two letters after ZPOL-
    return docs


def load_golden() -> list[dict]:
    return json.load(open(GOLDEN_PATH, encoding="utf-8"))


def load_oos() -> list[dict]:
    return json.load(open(OOS_PATH, encoding="utf-8"))


# ------------------------------------------------------------------ the Chroma index
def _client(path=CHROMA_DIR):
    import chromadb
    return chromadb.PersistentClient(path=str(path))


def _create_cosine_collection(client, name):
    try:                                                    # newer Chroma
        return client.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    except (TypeError, ValueError, AttributeError):                         # older Chroma
        return client.create_collection(name, metadata={"hnsw:space": "cosine"})


def build_index(persist_dir=CHROMA_DIR) -> dict:
    """(Re)build the persisted cosine collection. Returns the vectors and diagnostics for the report."""
    docs = load_corpus()
    embedder = get_embedder()
    vectors = embedder.encode([d["indexed"] for d in docs])
    assert vectors.shape == (len(docs), EMBED_DIM), f"unexpected embedding shape {vectors.shape}"
    norms = np.linalg.norm(vectors, axis=1)
    assert np.all(np.abs(norms - 1) < 1e-6), f"vectors are not unit length (max deviation {np.abs(norms - 1).max():.2e})"

    client = _client(persist_dir)
    try:
        client.delete_collection(COLLECTION)
    except Exception:                                       # noqa: BLE001 - nothing to delete on a first run
        pass
    col = _create_cosine_collection(client, COLLECTION)
    col.add(ids=[d["doc_id"] for d in docs], embeddings=vectors.tolist(), documents=[d["indexed"] for d in docs],
            metadatas=[{"category": d["category"]} for d in docs])
    assert col.count() == len(docs)
    return {"count": col.count(), "dim": int(vectors.shape[1]), "max_norm_dev": float(np.abs(norms - 1).max()),
            "min_norm_dev": float(np.abs(norms - 1).min()), "space": (col.configuration_json or {}) if hasattr(col, "configuration_json") else {}}


def filtered_query(query: str, category: str, n: int = 3, persist_dir=CHROMA_DIR) -> list[tuple[str, float, str]]:
    """Dense query restricted by metadata; similarity = 1 - cosine distance."""
    col = _client(persist_dir).get_collection(COLLECTION)
    q = get_embedder().encode([query])
    res = col.query(query_embeddings=q.tolist(), n_results=n, where={"category": category})
    return [(i, 1 - d, doc) for i, d, doc in zip(res["ids"][0], res["distances"][0], res["documents"][0])]


# ------------------------------------------------------------------ the four retrievers
class Retrievers:
    """dense, bm25, hybrid and hybrid_rerank over the same indexed strings."""

    def __init__(self, persist_dir=CHROMA_DIR):
        from rank_bm25 import BM25Okapi
        self.docs = load_corpus()
        self.ids = [d["doc_id"] for d in self.docs]
        self.text = {d["doc_id"]: d["text"] for d in self.docs}
        self.indexed = {d["doc_id"]: d["indexed"] for d in self.docs}
        self.embedder = get_embedder()
        self.col = _client(persist_dir).get_collection(COLLECTION)
        self.bm25 = BM25Okapi([bm25_tokens(d["indexed"]) for d in self.docs])

    # each returns a ranked list of (doc_id, score), best first
    def dense(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        res = self.col.query(query_embeddings=self.embedder.encode([query]).tolist(), n_results=k)
        return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def top_dense_similarity(self, query: str) -> float:
        return self.dense(query, k=1)[0][1]

    def bm25_rank(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(bm25_tokens(query))
        order = sorted((i for i in range(len(self.ids)) if scores[i] > 0), key=lambda i: (-scores[i], i))[:k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def hybrid(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        """Reciprocal rank fusion of the top 10 of dense and BM25: 1/(60 + rank) summed over the lists."""
        fused: dict[str, float] = {}
        for ranking in (self.dense(query, TOP_K), self.bm25_rank(query, TOP_K)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
        order = sorted(fused, key=lambda d: (-fused[d], self.ids.index(d)))[:k]
        return [(d, fused[d]) for d in order]

    def hybrid_rerank(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        candidates = [d for d, _ in self.hybrid(query, TOP_K)]
        scores = get_cross_encoder().score([(query, self.indexed[d]) for d in candidates])
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))[:k]
        return [(candidates[i], float(scores[i])) for i in order]

    def retrieve(self, name: str, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        return {"dense": self.dense, "bm25": self.bm25_rank, "hybrid": self.hybrid,
                "hybrid_rerank": self.hybrid_rerank}[name](query, k)


def rank_of(expected: str, ranking: list[tuple[str, float]]) -> int | None:
    for rank, (doc_id, _) in enumerate(ranking[:TOP_K], start=1):
        if doc_id == expected:
            return rank
    return None


def hit_rate_at(ranks: list, k: int = 3) -> float:
    return float(np.mean([r is not None and r <= k for r in ranks]))


def mean_reciprocal_rank(ranks: list) -> float:
    return float(np.mean([1.0 / r if r else 0.0 for r in ranks]))