# -*- coding: utf-8 -*-
"""Step3e route B: standalone LightRAG (lightrag-hku) global QA.

Route A (kotaemon built-in LightRAGIndex) blocked: LightRAG extraction LLM calls
timed out repeatedly (DeepSeek thinking model + kotaemon's default client timeout).
Route B builds LightRAG directly with our own llm_model_func (timeout=300) and
fastembed embedding_func; queries feed graph context into the same FullQAPipeline.

Usage (repo root, PYTHONUTF8=1):
  $env:STEP3_GRAPH='index';  .venv python scripts/step3/step3-graphrag.py
  $env:STEP3_GRAPH='probes'; .venv python scripts/step3/step3-graphrag.py
"""
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from theflow.settings import settings as flowsettings  # noqa: E402
from ktem.main import App  # noqa: E402
from ktem.index.file.ui import FileSelector  # noqa: E402
from ktem.components import reasonings  # noqa: E402
from kotaemon.base import BaseComponent, RetrievedDocument  # noqa: E402

CORPUS = REPO_ROOT / "corpus"
OUT = REPO_ROOT / "scripts" / "step3"
WORKDIR = REPO_ROOT / "ktem_app_data" / "user_data" / "lightrag_b"
PROBES_PATH = OUT / "graph-probes.jsonl"
REPORT_PATH = OUT / "GRAPH-RAG-REPORT.md"
INDEX_STATE = OUT / "graph-index-state.jsonl"

QUERIES = [
    {"id": "g1", "query": "2026 年最新简历规范与旧版简历规范的主要区别有哪些？"},
    {"id": "g2", "query": "六大行业中，研发技术岗位薪酬最高的是哪个行业？"},
    {"id": "g3", "query": "2026 届秋招产品经理岗位的面试流程包含哪些环节？"},
    {"id": "g4", "query": "语料中哪些虚构公司正在招聘数据分析师？各自的薪资区间是多少？"},
    {"id": "g5", "query": "星图科技在不同文档中出现的岗位与薪资信息，新旧版本有什么差异？"},
]


def log(msg):
    print(msg, flush=True)


COUNTERS = {"ok": 0, "fail": 0}
FULL_LOG = OUT / "graphrag-full.log"


def collect_files():
    files = []
    for f in sorted(CORPUS.rglob("*")):
        if f.is_file() and f.suffix.lower()[1:] in ("md", "html", "docx", "pdf"):
            if f.name == "README.md" and f.parent == CORPUS:
                continue
            files.append(f)
    return files


def read_file_text(f: Path) -> str:
    from custom.docx_reader import DocxReader
    from kotaemon.loaders import HtmlReader, PDFThumbnailReader, TxtReader

    fmt = f.suffix.lower()[1:]
    reader = {"md": TxtReader(), "html": HtmlReader(), "docx": DocxReader(), "pdf": PDFThumbnailReader()}[fmt]
    docs = reader.load_data(f, extra_info={"file_name": f.name})
    return "\n\n".join(d.text for d in docs if d.text)


def make_llm_func():
    spec = flowsettings.KH_LLMS["openai"]["spec"]
    import openai

    client = openai.AsyncOpenAI(
        base_url=spec.get("base_url") or "https://api.deepseek.com/v1",
        api_key=spec.get("api_key") or "none",
        timeout=300.0,
    )

    async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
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
            # deepseek-v4-flash thinking must be disabled, otherwise content is empty
            extra_body={"thinking": {"type": "disabled"}},
        )
        return resp.choices[0].message.content or ""

    async def counted_llm(prompt, system_prompt=None, history_messages=[], **kwargs):
        try:
            result = await llm_model_func(prompt, system_prompt, history_messages, **kwargs)
            COUNTERS["ok"] += 1
            return result
        except Exception as e:  # noqa: BLE001
            COUNTERS["fail"] += 1
            with FULL_LOG.open("a", encoding="utf-8") as lf:
                lf.write(f"LLM_FAIL {type(e).__name__}: {str(e)[:140]}\n")
                lf.flush()
            raise

    return counted_llm


def make_embedding_func():
    from kotaemon.embeddings import FastEmbedEmbeddings

    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

    async def embedding_func(texts: list[str]):
        import numpy as np

        out = emb(texts)
        return np.array([list(d.embedding) for d in out])

    return embedding_func


def build_rag():
    import asyncio

    from lightrag import LightRAG, QueryParam
    from lightrag.kg.shared_storage import initialize_pipeline_status
    from lightrag.utils import EmbeddingFunc

    workdir = os.environ.get("STEP3_GRAPH_WORKDIR", str(WORKDIR))
    rag = LightRAG(
        working_dir=workdir,
        llm_model_func=make_llm_func(),
        embedding_func=EmbeddingFunc(
            embedding_dim=512, max_token_size=512, func=make_embedding_func()
        ),
    )
    asyncio.run(rag.initialize_storages())
    asyncio.run(initialize_pipeline_status())
    return rag, QueryParam


def index_mode():
    import asyncio
    import shutil

    from lightrag import LightRAG
    from lightrag.kg.shared_storage import initialize_pipeline_status
    from lightrag.utils import EmbeddingFunc

    workdir = Path(os.environ.get("STEP3_GRAPH_WORKDIR", str(WORKDIR)))
    resume = os.environ.get("STEP3_GRAPH_RESUME") == "1"
    state_path = OUT / f"graphrag-state-{workdir.name}.jsonl"
    if not resume:
        shutil.rmtree(workdir, ignore_errors=True)
        if state_path.exists():
            state_path.unlink()
    done_names = set()
    if state_path.exists():
        for line in state_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if rec.get("status") == "ok":
                done_names.add(rec.get("file"))
        log(f"[B-INDEX] resume: {len(done_names)} files already ok")
    rag = LightRAG(
        working_dir=str(workdir),
        llm_model_func=make_llm_func(),
        embedding_func=EmbeddingFunc(
            embedding_dim=512, max_token_size=512, func=make_embedding_func()
        ),
    )
    asyncio.run(rag.initialize_storages())
    asyncio.run(initialize_pipeline_status())
    files = collect_files()
    subset = os.environ.get("STEP3_GRAPH_SUBSET", "")
    if subset:
        wanted = {s.strip() for s in subset.split(",") if s.strip()}
        files = [f for f in files if any(f.name.startswith(w) for w in wanted)]
    files = [f for f in files if f.name not in done_names]
    t0 = time.perf_counter()
    done = len(done_names)
    with state_path.open("a", encoding="utf-8") as sf:
        for f in files:
            text = read_file_text(f)
            if not text.strip():
                continue
            try:
                rag.insert(text)
            except Exception as e:  # noqa: BLE001
                log(f"[B-INDEX] FAIL {f.name}: {type(e).__name__}: {str(e)[:120]}")
                sf.write(json.dumps({"file": f.name, "status": "failed", "error": str(e)[:120]}, ensure_ascii=False) + "\n")
                sf.flush()
                continue
            done += 1
            log(f"[B-INDEX] {done}/{len(files)+len(done_names)} {f.name} ({time.perf_counter()-t0:.0f}s)")
            sf.write(json.dumps({"file": f.name, "status": "ok", "llm_ok": COUNTERS["ok"], "llm_fail": COUNTERS["fail"]}, ensure_ascii=False) + "\n")
            sf.flush()
    with FULL_LOG.open("a", encoding="utf-8") as lf:
        lf.write(f"SUMMARY workdir={workdir.name} files_done={done} llm_ok={COUNTERS['ok']} llm_fail={COUNTERS['fail']} elapsed={time.perf_counter()-t0:.0f}s\n")
        lf.flush()
    log(f"[B-INDEX] done={done} workdir={workdir} llm_ok={COUNTERS['ok']} llm_fail={COUNTERS['fail']} elapsed={time.perf_counter()-t0:.0f}s")


class GraphContextRetriever(BaseComponent):
    """Wrap LightRAG global-search context as a retriever for FullQAPipeline."""

    rag: object = None
    query_param: object = None
    last_query_sec: float = 0.0

    def run(self, text: str, doc_ids=None, *args, **kwargs) -> list[RetrievedDocument]:
        t0 = time.perf_counter()
        result = self.rag.query(text, param=self.query_param)
        self.last_query_sec = round(time.perf_counter() - t0, 2)
        result = result if isinstance(result, str) else str(result)
        if not result or result.strip() == "None":
            # fallback: local mode graph context
            from lightrag import QueryParam

            fallback = self.rag.query(text, param=QueryParam(mode="local", only_need_context=True))
            result = fallback if isinstance(fallback, str) else str(fallback)
        return [
            RetrievedDocument(
                text=str(result),
                metadata={"file_name": "LightRAG-global", "llm_trulens_score": 1.0},
                score=1.0,
            )
        ]


def run_qa(settings, retrievers, query, conv_id):
    state = {"app": {}, "pipeline": {}}
    qa = reasonings["simple"].get_pipeline(settings, state, retrievers)
    chat_text, info_text = "", ""
    t0 = time.perf_counter()
    try:
        stream = qa.stream(query, conv_id=conv_id, history=[])
        while True:
            r = next(stream)
            if r is None or not hasattr(r, "channel"):
                continue
            if r.channel == "chat" and r.content:
                chat_text += r.content
            elif r.channel == "info" and r.content:
                info_text += r.content
    except StopIteration:
        pass
    return chat_text.strip(), len(info_text.strip()), round(time.perf_counter() - t0, 2)


def probes_mode():
    from lightrag import QueryParam

    if os.environ.get("STEP3_GRAPH_ONLY") == "graph":
        # update only graph rows of the existing jsonl (hybrid rows untouched)
        existing = []
        if PROBES_PATH.exists():
            existing = [json.loads(l) for l in PROBES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        app = App()
        settings = app.default_settings.flatten()
        rag, _qp = build_rag()
        graph_retriever = GraphContextRetriever(
            rag=rag, query_param=QueryParam(mode="global", only_need_context=True)
        )
        graph_rows = []
        for q in QUERIES:
            ans, ev, secs = run_qa(settings, [graph_retriever], q["query"], f"graph-{q['id']}")
            row = {
                "id": q["id"], "mode": "graph", "query": q["query"],
                "answer": ans, "evidence_len": ev, "sec": secs,
                "note": f"LightRAG global 71篇全量(lightrag_full, thinking disabled), query_sec={graph_retriever.last_query_sec}",
            }
            graph_rows.append(row)
            log(f"[GRAPH-Q] {q['id']} query={graph_retriever.last_query_sec}s total={secs}s len={len(ans)}")
            with PROBES_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
        merged = [r for r in existing if r.get("mode") != "graph"] + graph_rows
        merged.sort(key=lambda r: (r["id"], 0 if r["mode"] == "graph" else 1))
        PROBES_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")
        log(f"[DONE] graph rows replaced in {PROBES_PATH}")
        return

    app = App()
    settings = app.default_settings.flatten()
    rag, _qp = build_rag()
    graph_retriever = GraphContextRetriever(
        rag=rag, query_param=QueryParam(mode="global", only_need_context=True)
    )

    file_index = app.index_manager.indices[0]
    file_index._selector_ui = FileSelector(app, file_index)
    main_ids = []
    for p in sorted(OUT.glob("fmt-*.json")):
        main_ids.extend(json.loads(p.read_text(encoding="utf-8"))["file_ids"])
    if "onnx_bge" in getattr(flowsettings, "KH_RERANKINGS", {}):
        from ktem.rerankings.manager import reranking_models_manager as rmm

        spec = flowsettings.KH_RERANKINGS["onnx_bge"]["spec"]
        info = rmm.info()
        if "onnx_bge" not in info:
            rmm.add("onnx_bge", spec, default=True)
        elif not info["onnx_bge"]["default"]:
            rmm.update("onnx_bge", spec, default=True)
    hybrid_retrievers = file_index.get_retriever_pipelines(settings, "default", ["select", main_ids, "default"])

    if PROBES_PATH.exists():
        PROBES_PATH.unlink()
    rows = []
    for q in QUERIES:
        ans, ev, secs = run_qa(settings, [graph_retriever], q["query"], f"graph-{q['id']}")
        g_row = {
            "id": q["id"], "mode": "graph", "query": q["query"],
            "answer": ans, "evidence_len": ev, "sec": secs,
            "note": f"LightRAG global, query_sec={graph_retriever.last_query_sec}",
        }
        log(f"[GRAPH-Q] {q['id']} query={graph_retriever.last_query_sec}s total={secs}s len={len(ans)}")
        with PROBES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(g_row, ensure_ascii=False) + "\n")
            f.flush()
        ans, ev, secs = run_qa(settings, hybrid_retrievers, q["query"], f"hybrid-{q['id']}")
        h_row = {
            "id": q["id"], "mode": "hybrid", "query": q["query"],
            "answer": ans, "evidence_len": ev, "sec": secs,
            "note": "主集合 hybrid+onnx rerank",
        }
        log(f"[HYBRID-Q] {q['id']} total={secs}s len={len(ans)}")
        with PROBES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(h_row, ensure_ascii=False) + "\n")
            f.flush()
        rows.append((g_row, h_row))

    table = "\n".join(
        f"| {g['id']} | {g['query'][:26]} | 待核对 | 待核对 | {g['sec']}s | {h['sec']}s |" for g, h in rows
    )
    report = REPORT_PATH.read_text(encoding="utf-8")
    report = report.replace(
        "| id | 查询 | graph 完整度 | hybrid 完整度 | graph 耗时 | hybrid 耗时 |",
        "| id | 查询 | graph 完整度 | hybrid 完整度 | graph 耗时 | hybrid 耗时 |\n" + table,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    log(f"[DONE] {PROBES_PATH}")


if __name__ == "__main__":
    mode = os.environ.get("STEP3_GRAPH")
    if mode == "index":
        index_mode()
    elif mode == "probes":
        probes_mode()
    else:
        raise SystemExit("set STEP3_GRAPH=index|probes")
