# -*- coding: utf-8 -*-
"""Step3d: structure-splitter collection A/B.

Usage (repo root, PYTHONUTF8=1):
  $env:STEP3_STRUCT='index';  .venv python scripts/step3/step3-struct.py   # build jobseek_struct
  $env:STEP3_STRUCT='probes'; .venv python scripts/step3/step3-struct.py   # 10 probes hybrid+rerank

Main collection (index_1, 86 chunks) is never touched: new Chroma collection
`jobseek_struct` + new LanceDB docstore under ktem_app_data/user_data/struct_*.
"""
import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from theflow.settings import settings as flowsettings  # noqa: E402
from ktem.main import App  # noqa: E402
from ktem.components import reasonings  # noqa: E402

from custom.docx_reader import DocxReader  # noqa: E402
from custom.structure_splitter import StructureSplitter  # noqa: E402
from custom.hybrid_retriever import HybridRetriever  # noqa: E402
from custom.onnx_reranker import ONNXReranking  # noqa: E402
from kotaemon.embeddings import FastEmbedEmbeddings  # noqa: E402
from kotaemon.loaders import HtmlReader, PDFThumbnailReader, TxtReader  # noqa: E402
from kotaemon.indices import VectorIndexing  # noqa: E402
from kotaemon.storages import ChromaVectorStore, LanceDBDocumentStore  # noqa: E402

CORPUS = REPO_ROOT / "corpus"
OUT = REPO_ROOT / "scripts" / "step3"
STRUCT_DIR = REPO_ROOT / "ktem_app_data" / "user_data"
MAP_PATH = OUT / "struct-map.json"
PROBES_PATH = OUT / "struct-probes.jsonl"
READERS = {
    "md": TxtReader(),
    "html": HtmlReader(),
    "docx": DocxReader(),
    "pdf": PDFThumbnailReader(),
}
RERANK_DIR = REPO_ROOT / "ktem_app_data" / "models" / "bge-reranker-base"

PROBES = [
    {"id": "p1", "type": "factual", "query": "云帆科技后端开发工程师岗位的薪资范围是多少？", "expect": ["jd-01"]},
    {"id": "p2", "type": "factual", "query": "投递简历时文件名的推荐格式是什么？", "expect": ["rg-08", "rg-12"]},
    {"id": "p3", "type": "factual", "query": "面试后的感谢信应该在什么时间发送？", "expect": ["iv-11"]},
    {"id": "p4", "type": "factual", "query": "极昼游戏招聘的游戏策划岗位月薪区间是多少？", "expect": ["jd-05"]},
    {"id": "p5", "type": "factual", "query": "2026 年 AI 岗位占全部技术岗的比例是多少？", "expect": ["in-01"]},
    {"id": "g1", "type": "global", "query": "2026 年最新简历规范与旧版简历规范的主要区别有哪些？", "expect": ["rg-01", "rg-05"]},
    {"id": "g2", "type": "global", "query": "六大行业中，研发技术岗位薪酬最高的是哪个行业？", "expect": ["in-12"]},
    {"id": "g3", "type": "global", "query": "2026 届秋招产品经理岗位的面试流程包含哪些环节？", "expect": ["iv-02"]},
    {"id": "t1", "type": "trap", "query": "简历上需要填写年龄和婚姻状况吗？", "expect": ["rg-01"], "trap_doc": "rg-05"},
    {"id": "t2", "type": "trap", "query": "星图科技数据分析师岗位现在的薪资是多少？", "expect": ["jd-09"], "trap_doc": "jd-13"},
]


def log(msg):
    print(msg, flush=True)


def collect_files():
    files = []
    for f in sorted(CORPUS.rglob("*")):
        if f.is_file() and f.suffix.lower()[1:] in READERS:
            if f.name == "README.md" and f.parent == CORPUS:
                continue
            files.append(f)
    return files


def index_mode():
    from ktem.index.file.ui import FileSelector  # noqa: F401

    import shutil

    fmt_filter = os.environ.get("STEP3_STRUCT_FMT")
    if fmt_filter == "md":
        for d in (STRUCT_DIR / "struct_vectorstore", STRUCT_DIR / "struct_docstore"):
            shutil.rmtree(d, ignore_errors=True)
    vs = ChromaVectorStore(path=str(STRUCT_DIR / "struct_vectorstore"), collection_name="jobseek_struct")
    ds = LanceDBDocumentStore(path=str(STRUCT_DIR / "struct_docstore"), collection_name="jobseek_struct")
    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    splitter = StructureSplitter(chunk_size=500, overlap=80)
    indexer = VectorIndexing(cache_dir=None, vector_store=vs, doc_store=ds, embedding=emb)

    prev = json.loads(MAP_PATH.read_text(encoding="utf-8")) if MAP_PATH.exists() else {}
    chunk_map: dict[str, list[str]] = prev.get("map", {})
    by_name: dict[str, str] = prev.get("by_name", {})
    per_fmt: dict[str, dict] = prev.get("per_fmt", {})
    t0 = time.perf_counter()
    for f in collect_files():
        fmt = f.suffix.lower()[1:]
        if fmt_filter and fmt != fmt_filter:
            continue
        if f.name in by_name:  # resume after native crash
            continue
        fid = str(uuid.uuid4())
        extra = {"file_id": fid, "file_name": f.name}
        docs = READERS[fmt].load_data(f, extra_info=extra)
        chunks = splitter.run(docs)
        for c in chunks:
            c.doc_id = str(uuid.uuid4())
        indexer.run(chunks)
        chunk_map[fid] = [c.doc_id for c in chunks]
        by_name[f.name] = fid
        per_fmt.setdefault(fmt, {"files": 0, "chunks": 0})
        per_fmt[fmt]["files"] += 1
        per_fmt[fmt]["chunks"] += len(chunks)
        log(f"[STRUCT] {fmt} {f.name}: {len(chunks)} chunks")
        # incremental persistence: a native crash keeps completed files in the map
        MAP_PATH.write_text(json.dumps(
            {"map": chunk_map, "by_name": by_name, "per_fmt": per_fmt, "total_chunks": sum(s["chunks"] for s in per_fmt.values()), "elapsed_sec": round(time.perf_counter() - t0, 1)},
            ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed = round(time.perf_counter() - t0, 1)
    total = sum(s["chunks"] for s in per_fmt.values())
    MAP_PATH.write_text(json.dumps({"map": chunk_map, "by_name": by_name, "per_fmt": per_fmt, "total_chunks": total, "elapsed_sec": elapsed}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[STRUCT] done: total_chunks={total} elapsed={elapsed}s map={MAP_PATH}")


def probes_mode():
    data = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    chunk_map = data["map"]
    app = App()
    settings = app.default_settings.flatten()

    emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    vs = ChromaVectorStore(path=str(STRUCT_DIR / "struct_vectorstore"), collection_name="jobseek_struct")
    ds = LanceDBDocumentStore(path=str(STRUCT_DIR / "struct_docstore"), collection_name="jobseek_struct")
    rr = ONNXReranking(model_dir=str(RERANK_DIR), model_file="model_int8.onnx")
    retriever = HybridRetriever(
        embedding=emb, top_k=10, retrieval_mode="vector", llm_scorer=None,
        rerankers=[rr], chunk_map=chunk_map,
    )
    retriever.VS = vs
    retriever.DS = ds
    doc_ids = list(chunk_map.keys())
    retriever.set_run({".doc_ids": doc_ids}, temp=False)  # reasoning pipeline calls retriever without doc_ids
    log(f"[STRUCT-PROBES] files={len(doc_ids)} chunks={data['total_chunks']}")

    if PROBES_PATH.exists():
        PROBES_PATH.unlink()
    for probe in PROBES:
        line = {
            "id": probe["id"], "type": probe["type"], "query": probe["query"],
            "expect": probe["expect"], "trap_doc": probe.get("trap_doc"), "note": probe.get("note", ""),
            "top3": [], "hit_expect": False, "answer": "", "info_panel_len": 0,
            "retrieval_sec": None, "rerank_sec": None,
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        t0 = time.perf_counter()
        try:
            docs = retriever.run(probe["query"], doc_ids)
        except Exception as e:  # noqa: BLE001
            line["retrieval_error"] = f"{type(e).__name__}: {e}"
            docs = []
        line["retrieval_sec"] = round(time.perf_counter() - t0, 4)
        line["rerank_sec"] = getattr(retriever, "last_rerank_sec", None)
        for d in docs[:3]:
            meta = d.metadata or {}
            line["top3"].append({
                "chunk_id": d.doc_id,
                "file_id": meta.get("file_id"),
                "file_name": meta.get("file_name"),
                "score": getattr(d, "score", None),
            })

        state = {"app": {}, "pipeline": {}}
        qa = reasonings["simple"].get_pipeline(settings, state, [retriever])
        chat_text, info_text = "", ""
        try:
            stream = qa.stream(probe["query"], conv_id=f"struct-{probe['id']}", history=[])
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
        line["answer"] = chat_text.strip()
        line["info_panel_len"] = len(info_text.strip())
        with PROBES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
        log(f"[PROBE] {probe['id']} t={line['retrieval_sec']}s rerank={line['rerank_sec']}s answer_len={len(chat_text)}")
    log(f"[DONE] {PROBES_PATH}")


if __name__ == "__main__":
    mode = os.environ.get("STEP3_STRUCT")
    if mode == "index":
        index_mode()
    elif mode == "probes":
        probes_mode()
    else:
        raise SystemExit("set STEP3_STRUCT=index|probes")
