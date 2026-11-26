# -*- coding: utf-8 -*-
"""Step4a retrieval eval: 3 pipelines x 40 golden queries. Zero LLM calls.

A = default vector retrieval (DocumentRetrievalPipeline, retrieval_mode=vector, no rerank)
B = hybrid+onnx-rerank on main collection
C = hybrid+onnx-rerank on structure collection (jobseek_struct)
"""
import json
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from theflow.settings import settings as flowsettings  # noqa: E402
from ktem.main import App  # noqa: E402
from ktem.index.file.pipelines import DocumentRetrievalPipeline  # noqa: E402
from ktem.embeddings.manager import embedding_models_manager  # noqa: E402
from custom.hybrid_retriever import HybridRetriever  # noqa: E402
from custom.onnx_reranker import ONNXReranking  # noqa: E402
from kotaemon.storages import ChromaVectorStore, LanceDBDocumentStore  # noqa: E402

OUT = REPO_ROOT / "scripts" / "step4"
OUT.mkdir(parents=True, exist_ok=True)
GOLDEN = OUT / "golden-set.jsonl"
RESULTS = OUT / "retrieval-results.jsonl"
METRICS = OUT / "retrieval-metrics.json"
RERANK_DIR = REPO_ROOT / "ktem_app_data" / "models" / "bge-reranker-base"
STRUCT_DIR = REPO_ROOT / "ktem_app_data" / "user_data"


def doc_id_of(name):
    if not name:
        return None
    m = re.match(r"^((?:rg|iv|jd|in)-\d+(?:-pdf)?)", Path(name).stem)
    return m.group(1) if m else Path(name).stem


def log(msg):
    print(msg, flush=True)


def main():
    golden = [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    app = App()
    index = app.index_manager.indices[0]
    main_ids = []
    for p in sorted((REPO_ROOT / "scripts" / "step3").glob("fmt-*.json")):
        main_ids.extend(json.loads(p.read_text(encoding="utf-8"))["file_ids"])

    emb = embedding_models_manager[embedding_models_manager.get_default_name()]
    rr = ONNXReranking(model_dir=str(RERANK_DIR), model_file="model_int8.onnx")

    # A: default vector retrieval, no rerank, no llm scoring
    retA = DocumentRetrievalPipeline(
        embedding=emb, top_k=10, retrieval_mode="vector", llm_scorer=None, rerankers=[],
        get_extra_table=False, mmr=False,
    )
    retA.Source = index._resources["Source"]
    retA.Index = index._resources["Index"]
    retA.VS = index._vs
    retA.DS = index._docstore
    retA.FSPath = index._fs_path
    retA.user_id = "default"

    # B: hybrid + onnx rerank on main collection
    retB = HybridRetriever(
        embedding=emb, top_k=10, retrieval_mode="vector", llm_scorer=None, rerankers=[rr],
        get_extra_table=False, mmr=False,
    )
    retB.Source = index._resources["Source"]
    retB.Index = index._resources["Index"]
    retB.VS = index._vs
    retB.DS = index._docstore
    retB.FSPath = index._fs_path
    retB.user_id = "default"

    # C: hybrid + onnx rerank on structure collection
    struct_map = json.loads((REPO_ROOT / "scripts" / "step3" / "struct-map.json").read_text(encoding="utf-8"))["map"]
    vsC = ChromaVectorStore(path=str(STRUCT_DIR / "struct_vectorstore"), collection_name="jobseek_struct")
    dsC = LanceDBDocumentStore(path=str(STRUCT_DIR / "struct_docstore"), collection_name="jobseek_struct")
    retC = HybridRetriever(
        embedding=emb, top_k=10, retrieval_mode="vector", llm_scorer=None, rerankers=[rr],
        get_extra_table=False, mmr=False, chunk_map=struct_map,
    )
    retC.Source = index._resources["Source"]
    retC.Index = index._resources["Index"]
    retC.VS = vsC
    retC.DS = dsC
    retC.FSPath = index._fs_path
    retC.user_id = "default"

    pipelines = {"A": (retA, main_ids), "B": (retB, main_ids), "C": (retC, list(struct_map.keys()))}

    if RESULTS.exists():
        RESULTS.unlink()
    raw = {}
    for name, (retriever, ids) in pipelines.items():
        log(f"[PIPE] {name} start")
        for q in golden:
            t0 = time.perf_counter()
            try:
                docs = retriever.run(q["query"], ids)
            except Exception as e:  # noqa: BLE001
                log(f"[PIPE] {name} {q['id']} ERROR {type(e).__name__}: {str(e)[:100]}")
                docs = []
            sec = round(time.perf_counter() - t0, 4)
            doc_ids = []
            for d in docs[:10]:
                did = doc_id_of((d.metadata or {}).get("file_name"))
                if did and did not in doc_ids:
                    doc_ids.append(did)
            row = {"id": q["id"], "pipeline": name, "doc_ids": doc_ids, "sec": sec}
            raw.setdefault(name, {})[q["id"]] = row
            with RESULTS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            log(f"[PIPE] {name} {q['id']} top10={doc_ids[:5]}... t={sec}s")
        log(f"[PIPE] {name} done")

    # metrics
    def rank_hit(doc_ids, expects):
        for rank, did in enumerate(doc_ids, start=1):
            if did in expects:
                return rank
        return 0

    def metrics_for(name):
        rows = raw[name]
        m = {"recall@3": 0, "mrr": 0.0, "hit@1": 0, "by_type": {}}
        n = 0
        for q in golden:
            dids = rows[q["id"]]["doc_ids"]
            rank = rank_hit(dids, q["expect"])
            if rank and rank <= 3:
                m["recall@3"] += 1
            if rank == 1:
                m["hit@1"] += 1
            m["mrr"] += (1.0 / rank) if rank else 0.0
            t = q["type"]
            b = m["by_type"].setdefault(t, {"recall@3": 0, "mrr": 0.0, "hit@1": 0, "n": 0})
            b["n"] += 1
            if rank and rank <= 3:
                b["recall@3"] += 1
            if rank == 1:
                b["hit@1"] += 1
            b["mrr"] += (1.0 / rank) if rank else 0.0
            n += 1
        m["recall@3"] = round(m["recall@3"] / n, 4)
        m["mrr"] = round(m["mrr"] / n, 4)
        m["hit@1"] = round(m["hit@1"] / n, 4)
        for t, b in m["by_type"].items():
            b["recall@3"] = round(b["recall@3"] / b["n"], 4)
            b["mrr"] = round(b["mrr"] / b["n"], 4)
            b["hit@1"] = round(b["hit@1"] / b["n"], 4)
        return m

    out = {name: metrics_for(name) for name in pipelines}
    METRICS.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[DONE] metrics={METRICS}")
    for name, m in out.items():
        log(f"[METRIC] {name}: recall@3={m['recall@3']} mrr={m['mrr']} hit@1={m['hit@1']}")


if __name__ == "__main__":
    main()
