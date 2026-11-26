# -*- coding: utf-8 -*-
"""custom hybrid retriever: char-bigram BM25 + vector retrieval, RRF fusion (k=60).

Zero extra deps (no jieba/torch). Subclasses ktem's DocumentRetrievalPipeline so the
framework's get_pipeline() (embedding / top_k / reranker wiring) applies unchanged;
only run() is overridden.

Opt-in via flowsettings (default off, original pipeline untouched):
    KH_ENABLE_HYBRID_RETRIEVER=true  ->  FILE_INDEX_RETRIEVER_PIPELINES = [custom.hybrid_retriever.HybridRetriever]
"""
import math
import re
from collections import Counter, defaultdict
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ktem.db.models import engine
from ktem.index.file.pipelines import DocumentRetrievalPipeline
from kotaemon.base import RetrievedDocument
from kotaemon.indices import VectorRetrieval
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Character-bigram tokenization for CJK runs; whole-word tokens for latin/digit runs."""
    tokens: list[str] = []
    for run in re.findall(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+", (text or "").lower()):
        if _CJK.match(run):
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            tokens.extend(_WORD.findall(run))
    return tokens


class BigramBM25:
    """Zero-dependency BM25 over bigram tokens (k1=1.5, b=0.75)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs: dict[str, Counter] = {}
        self._len: dict[str, int] = {}
        self._df: Counter = Counter()
        self._avgdl: float = 0.0
        self._n: int = 0

    def add(self, doc_id: str, text: str) -> None:
        tf = Counter(tokenize(text))
        if not tf:
            return
        self._docs[doc_id] = tf
        self._len[doc_id] = sum(tf.values())
        for term in tf:
            self._df[term] += 1
        self._n += 1

    def finish(self) -> None:
        if self._n:
            self._avgdl = sum(self._len.values()) / self._n

    def search(self, query: str, k: int = 40) -> list[tuple[str, float]]:
        qtf = Counter(tokenize(query))
        if not self._docs or not qtf:
            return []
        scores: dict[str, float] = defaultdict(float)
        for term, qf in qtf.items():
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
            for doc_id, tf in self._docs.items():
                f = tf.get(term, 0)
                if f == 0:
                    continue
                dl = self._len[doc_id]
                denom = f + self.k1 * (1 - self.b + self.b * dl / max(self._avgdl, 1.0))
                scores[doc_id] += idf * qf * f * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return ranked


class HybridRetriever(DocumentRetrievalPipeline):
    """Vector + char-bigram BM25 fused with RRF (rrf_k=60)."""

    rrf_k: int = 60  # fixed RRF constant, documented in HYBRID-REPORT.md
    last_rerank_sec: float = 0.0  # instrumented for Step3c probes
    chunk_map: dict = {}  # Step3d: optional {file_id: [chunk ids]} bypassing SQL relation rows

    def run(
        self, text: str, doc_ids: Optional[list[str]] = None, *args, **kwargs
    ) -> list[RetrievedDocument]:
        # resolve selected files to chunk ids (same logic as parent)
        if doc_ids:
            flatten_ids: list[str] = []
            for did in doc_ids:
                if did is None:
                    continue
                if isinstance(did, str) and did.startswith("["):
                    import json

                    flatten_ids.extend(json.loads(did))
                else:
                    flatten_ids.append(did)
            doc_ids = flatten_ids
        if not doc_ids:
            return []

        if self.chunk_map:
            chunk_ids = []
            for did in doc_ids:
                chunk_ids.extend(self.chunk_map.get(did, []))
        else:
            with Session(engine) as sess:
                stmt = select(self.Index).where(
                    self.Index.relation_type == "document",
                    self.Index.source_id.in_(doc_ids),
                )
                chunk_ids = [r[0].target_id for r in sess.execute(stmt).all()]
        if not chunk_ids:
            return []

        filters = MetadataFilters(
            filters=[
                MetadataFilter(key="file_id", value=doc_ids, operator=FilterOperator.IN)
            ],
            condition=FilterCondition.OR,
        )
        candidate_k = max(self.top_k * 4, 20)

        # vector branch
        vr = VectorRetrieval(
            embedding=self.embedding,
            vector_store=self.VS,
            doc_store=self.DS,
            retrieval_mode="vector",
        )
        vdocs = vr(text=text, top_k=candidate_k, scope=chunk_ids, filters=filters)

        # bm25 branch over in-scope chunk texts
        bm = BigramBM25()
        for d in self.DS.get(chunk_ids):
            bm.add(getattr(d, "doc_id", None) or d.to_dict().get("doc_id", ""), getattr(d, "text", ""))
        bm.finish()
        bres = bm.search(text, k=candidate_k)

        # RRF fusion
        rrf: dict[str, float] = defaultdict(float)
        for rank, d in enumerate(vdocs):
            rrf[getattr(d, "doc_id", "")] += 1.0 / (self.rrf_k + rank + 1)
        for rank, (cid, _score) in enumerate(bres):
            rrf[cid] += 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(rrf.items(), key=lambda kv: -kv[1])[: self.top_k]
        dmap = {
            getattr(d, "doc_id", None) or d.to_dict().get("doc_id", ""): d
            for d in self.DS.get([cid for cid, _ in ranked])
        }
        results = [
            RetrievedDocument(**dmap[cid].to_dict(), score=round(rrf[cid], 6))
            for cid, _ in ranked
            if cid in dmap
        ]

        # optional rerank stage (e.g. custom.onnx_reranker.ONNXReranking) after top-k
        self.last_rerank_sec = 0.0
        if self.rerankers:
            import time

            t0 = time.perf_counter()
            for reranker in self.rerankers:
                from kotaemon.indices.rankings import LLMReranking

                if isinstance(reranker, LLMReranking):
                    results = results[: self.top_k]
                results = reranker.run(documents=results, query=text)
            results = results[: self.top_k]
            self.last_rerank_sec = round(time.perf_counter() - t0, 4)
        return results
