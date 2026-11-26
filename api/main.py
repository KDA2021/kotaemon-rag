# -*- coding: utf-8 -*-
"""FastAPI layer with dual-pipeline routing:

- hybrid path: main collection + HybridRetriever (bigram BM25 + vector RRF) +
  ONNX reranker + inline-citation answering (thinking disabled via Step3f patch)
- graph  path: LightRAG global search over ktem_app_data/user_data/lightrag_full
  (lazy-built on first use; failure falls back to hybrid)

Endpoints:
  GET  /health -> status, docs, chunks, switches, graph availability
  POST /ask    -> {query, top_k?, mode?} -> {answer, citations[], inline_marks, latency_ms, mode}
"""
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402

# fast_langdetect lite patch (Step3 lesson): avoid downloading lid.176.bin (125MB,
# source throttled in this sandbox); bundled lid.176.ftz (938KB) is used instead.
import fast_langdetect.infer as _fli  # noqa: E402

_fli._default_detector = _fli.LangDetector(_fli.LangDetectConfig(model="lite"))

from theflow.settings import settings as flowsettings  # noqa: E402
from ktem.main import App  # noqa: E402
from ktem.components import reasonings  # noqa: E402
from ktem.index.file.ui import FileSelector  # noqa: E402
from ktem.embeddings.manager import embedding_models_manager  # noqa: E402
from custom.hybrid_retriever import HybridRetriever  # noqa: E402
from custom.onnx_reranker import ONNXReranking  # noqa: E402

_DOC_ID_RE = re.compile(r"^((?:rg|iv|jd|in)-\d+(?:-pdf)?)")

# ---- 零成本路由规则（集中定义）----
# 命中关键词 => graph（全局/对比/聚合类）；未命中 => hybrid（事实/陷阱类兜底）。
GRAPH_KEYWORDS = [
    "区别", "对比", "差异", "汇总", "哪些", "整体", "流程",
    "概况", "怎么样", "如何", "几轮", "环节", "主要", "最高",
]


def classify(query: str) -> str:
    """zero-cost rule classifier: graph | hybrid (hybrid is the default fallback)."""
    q = (query or "").strip()
    for kw in GRAPH_KEYWORDS:
        if kw in q:
            return "graph"
    return "hybrid"


def _doc_id_of(name):
    if not name:
        return ""
    m = _DOC_ID_RE.match(Path(name).stem)
    return m.group(1) if m else Path(name).stem


def _build_hybrid():
    app_ctx = App()
    settings = app_ctx.default_settings.flatten()
    settings["reasoning.options.simple.highlight_citation"] = "inline"
    index = app_ctx.index_manager.indices[0]
    index._selector_ui = FileSelector(app_ctx, index)

    file_ids = []
    for p in sorted((REPO_ROOT / "scripts" / "step3").glob("fmt-*.json")):
        file_ids.extend(json.loads(p.read_text(encoding="utf-8"))["file_ids"])

    emb = embedding_models_manager[embedding_models_manager.get_default_name()]
    rr = ONNXReranking(
        model_dir=str(REPO_ROOT / "ktem_app_data" / "models" / "bge-reranker-base"),
        model_file="model_int8.onnx",
    )
    retriever = HybridRetriever(
        embedding=emb, top_k=10, retrieval_mode="vector",
        llm_scorer=None, rerankers=[rr], get_extra_table=False, mmr=False,
    )
    retriever.Source = index._resources["Source"]
    retriever.Index = index._resources["Index"]
    retriever.VS = index._vs
    retriever.DS = index._docstore
    retriever.FSPath = index._fs_path
    retriever.user_id = "default"
    retriever.set_run({".doc_ids": file_ids}, temp=False)

    chunks = sum(
        json.loads(p.read_text(encoding="utf-8"))["stat"]["chunks"]
        for p in sorted((REPO_ROOT / "scripts" / "step3").glob("fmt-*.json"))
    )
    return settings, retriever, file_ids, chunks


_SETTINGS, _RETRIEVER, _IDS, _CHUNKS = _build_hybrid()
_HYBRID_ON = "custom.hybrid_retriever.HybridRetriever" in getattr(
    flowsettings, "FILE_INDEX_RETRIEVER_PIPELINES", []
)
_RERANK_ON = "onnx_bge" in getattr(flowsettings, "KH_RERANKINGS", {})

app = FastAPI(title="kotaemon RAG API", version="1.1.0")


class AskRequest(BaseModel):
    query: str
    top_k: int = 10
    mode: str = "auto"  # auto | hybrid | graph


# ---- LightRAG client (lazy) ----
_GRAPH = {"rag": None, "query_param": None, "error": None, "entities": None}


def _graph_entities():
    p = REPO_ROOT / "ktem_app_data" / "user_data" / "lightrag_full" / "vdb_entities.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return len(data.get("data", []))
    except Exception:  # noqa: BLE001
        return None


def _run_async_in_thread(coro):
    """asyncio.run that works even from a thread with a running event loop (uvicorn)."""
    import asyncio
    import threading

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box = {}

    def runner():
        box["value"] = asyncio.run(coro)

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    t.join()
    return box.get("value")


def _build_graph():
    """Lazy LightRAG build (thinking disabled, fastembed embedding, lightrag_full)."""
    from lightrag import LightRAG, QueryParam
    from lightrag.kg.shared_storage import initialize_pipeline_status
    from lightrag.utils import EmbeddingFunc

    spec = flowsettings.KH_LLMS["openai"]["spec"]
    import openai

    client = openai.AsyncOpenAI(
        base_url=spec.get("base_url") or "https://api.deepseek.com/v1",
        api_key=spec.get("api_key") or "none",
        timeout=300.0,
    )

    async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})
        resp = await client.chat.completions.create(
            model=spec.get("model", "deepseek-v4-flash"),
            messages=messages,
            max_tokens=kwargs.get("max_tokens", 1500),
            temperature=0.2,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return resp.choices[0].message.content or ""

    from kotaemon.embeddings import FastEmbedEmbeddings

    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

    async def embedding_func(texts):
        import numpy as np

        out = emb(texts)
        return np.array([list(d.embedding) for d in out])

    workdir = str(REPO_ROOT / "ktem_app_data" / "user_data" / "lightrag_full")
    rag = LightRAG(
        working_dir=workdir,
        llm_model_func=llm_func,
        embedding_func=EmbeddingFunc(embedding_dim=512, max_token_size=512, func=embedding_func),
    )
    _run_async_in_thread(rag.initialize_storages())
    _run_async_in_thread(initialize_pipeline_status())
    return rag, QueryParam


def _get_graph():
    if _GRAPH["rag"] is None:
        try:
            rag, qp = _build_graph()
            _GRAPH["rag"] = rag
            _GRAPH["query_param"] = qp(mode="global", only_need_context=True)
            _GRAPH["entities"] = _graph_entities()
        except Exception as e:  # noqa: BLE001
            _GRAPH["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return _GRAPH


def _ask_hybrid(query, top_k):
    top_docs = _RETRIEVER.run(query, _IDS)
    seen = set()
    citations = []
    for d in top_docs[: max(1, min(top_k, 20))]:
        name = (d.metadata or {}).get("file_name", "")
        did = _doc_id_of(name)
        if not did or did in seen:
            continue
        seen.add(did)
        citations.append({"doc_id": did, "title": did, "source": name})

    state = {"app": {}, "pipeline": {}}
    qa = reasonings["simple"].get_pipeline(_SETTINGS, state, [_RETRIEVER])
    chat_text = ""
    stream = qa.stream(query, conv_id=f"api-{int(time.perf_counter()*1000)}", history=[])
    try:
        while True:
            r = next(stream)
            if r is None or not hasattr(r, "channel"):
                continue
            if r.channel == "chat" and r.content:
                chat_text += r.content
    except StopIteration:
        pass
    marks = re.findall(r"[\[【]\d+[\]】]", chat_text)
    return chat_text.strip(), citations, len(marks)


def _sync_in_thread(fn):
    """Run a sync callable in a fresh thread (mirrors Step3 main-thread LightRAG usage)."""
    import threading

    box = {}

    def runner():
        try:
            box["value"] = fn()
        except Exception as e:  # noqa: BLE001
            box["error"] = e

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _ask_graph(query):
    """LightRAG global search -> direct answering LLM (thinking disabled)."""
    g = _get_graph()
    if g["rag"] is None:
        raise RuntimeError(f"graph unavailable: {g['error']}")

    try:
        context = _sync_in_thread(lambda: g["rag"].query(query, param=g["query_param"]))
    except Exception as e:  # noqa: BLE001
        note = f"{type(e).__name__}: {str(e)[:120]}"
        (REPO_ROOT / "api" / "graph-errors.log").open("a", encoding="utf-8").write(note + "\n")
        raise RuntimeError(note)
    context = context if isinstance(context, str) else str(context)
    if not context or context.strip() in ("None", ""):
        raise RuntimeError("graph returned empty context")

    spec = flowsettings.KH_LLMS["openai"]["spec"]
    import openai

    client = openai.OpenAI(
        base_url=spec.get("base_url") or "https://api.deepseek.com/v1",
        api_key=spec.get("api_key") or "none",
        timeout=300.0,
    )
    resp = client.chat.completions.create(
        model=spec.get("model", "deepseek-v4-flash"),
        messages=[
            {"role": "system", "content": "你是求职领域问答助手。仅依据给定上下文回答，用中文，简洁准确。"},
            {"role": "user", "content": f"上下文：\n{context[:12000]}\n\n问题：{query}"},
        ],
        temperature=0,
        max_tokens=1500,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return (resp.choices[0].message.content or "").strip()


@app.get("/health")
def health():
    _get_graph()  # ensure graph client built (loading storages is zero-LLM)
    graph_ok = _GRAPH["rag"] is not None
    entities = _GRAPH["entities"] if graph_ok else _graph_entities()
    return {
        "status": "ok",
        "docs": len(_IDS),
        "chunks": _CHUNKS,
        "switches": {"hybrid": _HYBRID_ON, "reranker": _RERANK_ON},
        "graph": {
            "available": graph_ok,
            "entities": entities,
            "working_dir": "lightrag_full",
        },
    }


@app.post("/ask")
def ask(req: AskRequest):
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=422, detail={"error": "query must not be empty"})
    mode = req.mode if req.mode in ("hybrid", "graph") else classify(query)
    t0 = time.perf_counter()
    try:
        if mode == "graph":
            try:
                answer = _ask_graph(query)
                citations, marks = [], 0
            except Exception:  # noqa: BLE001
                mode = "hybrid-fallback"
                answer, citations, marks = _ask_hybrid(query, req.top_k)
        else:
            answer, citations, marks = _ask_hybrid(query, req.top_k)
    except StopIteration:
        pass
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail={"error": "answering pipeline failed"})

    return {
        "answer": answer,
        "citations": citations,
        "inline_marks": marks,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
        "mode": mode,
    }
