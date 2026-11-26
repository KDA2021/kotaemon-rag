# -*- coding: utf-8 -*-
"""Step3a: full-corpus indexing (per-format isolated processes) + 10 baseline probes.

Usage (from kotaemon repo root, with PYTHONUTF8=1):
  .venv\Scripts\python.exe scripts\step3\step3-index.py            # orchestrate: spawns per-format children, then probes
  $env:STEP3_FMT='html'; ... step3-index.py                        # child: index one format, write fmt-<fmt>.json
  $env:STEP3_PROBES='1'; ... step3-index.py                        # merge stats, probes, finalize report
"""
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))  # ktem/pages/chat/control.py does `import flowsettings`

from theflow.settings import settings as flowsettings  # noqa: E402
from ktem.main import App  # noqa: E402
from ktem.index.file.ui import FileSelector  # noqa: E402
from ktem.components import reasonings  # noqa: E402

CORPUS = REPO_ROOT / "corpus"
OUT = REPO_ROOT / "scripts" / "step3"
OUT.mkdir(parents=True, exist_ok=True)
PROBES_PATH = OUT / "baseline-probes.jsonl"
REPORT_PATH = OUT / "BASELINE-SNAPSHOT.md"
FORMATS = ["md", "html", "docx", "pdf"]

PROBES = [
    {"id": "p1", "type": "factual", "query": "云帆科技后端开发工程师岗位的薪资范围是多少？", "expect": ["jd-01"]},
    {"id": "p2", "type": "factual", "query": "投递简历时文件名的推荐格式是什么？", "expect": ["rg-08", "rg-12"]},
    {"id": "p3", "type": "factual", "query": "面试后的感谢信应该在什么时间发送？", "expect": ["iv-11"]},
    {"id": "p4", "type": "factual", "query": "极昼游戏招聘的游戏策划岗位月薪区间是多少？", "expect": ["jd-05"]},
    {"id": "p5", "type": "factual", "query": "2026 年 AI 岗位占全部技术岗的比例是多少？", "expect": ["in-01"]},
    {"id": "g1", "type": "global", "query": "2026 年最新简历规范与旧版简历规范的主要区别有哪些？", "expect": ["rg-01", "rg-05"]},
    {"id": "g2", "type": "global", "query": "六大行业中，研发技术岗位薪酬最高的是哪个行业？", "expect": ["in-12"]},
    {"id": "g3", "type": "global", "query": "2026 届秋招产品经理岗位的面试流程包含哪些环节？", "expect": ["iv-02"]},
    {"id": "t1", "type": "trap", "query": "简历上需要填写年龄和婚姻状况吗？", "expect": ["rg-01"], "trap_doc": "rg-05", "note": "正确答案必须来自新版规范 rg-01（不填）；陷阱 rg-05 会答必填"},
    {"id": "t2", "type": "trap", "query": "星图科技数据分析师岗位现在的薪资是多少？", "expect": ["jd-09"], "trap_doc": "jd-13", "note": "正确答案必须来自新版 JD jd-09（18-28K）；陷阱 jd-13 会答 15-20K"},
]


def log(msg):
    print(msg, flush=True)


def collect_files():
    files_by_fmt = {}
    for f in sorted(CORPUS.rglob("*")):
        if f.is_file() and f.suffix.lower()[1:] in FORMATS:
            if f.name == "README.md" and f.parent == CORPUS:
                continue
            files_by_fmt.setdefault(f.suffix.lower()[1:], []).append(str(f))
    return files_by_fmt


def count_chunks(index, file_ids):
    from sqlmodel import Session, select
    from ktem.db.engine import engine
    IndexTable = index._resources["Index"]
    Source = index._resources["Source"]
    per_fmt = {}
    total = 0
    with Session(engine) as sess:
        for file_id in file_ids:
            src = sess.get(Source, file_id)
            suffix = Path(src.name).suffix.lower()[1:] if src and src.name else "?"
            n = len(sess.execute(select(IndexTable).where(
                IndexTable.relation_type == "document", IndexTable.source_id == file_id
            )).all())
            per_fmt[suffix] = per_fmt.get(suffix, 0) + n
            total += n
    return per_fmt, total


def index_format(fmt, files):
    app = App()
    settings = app.default_settings.flatten()
    index = app.index_manager.indices[0]
    fmt_stat = {"files": len(files), "success": 0, "failed": 0, "chunks": 0, "errors": [], "files_detail": []}
    file_ids = []
    t0 = time.perf_counter()
    pipeline = index.get_indexing_pipeline(settings, "default")
    log(f"[INDEX] format={fmt} files={len(files)}")
    try:
        out = pipeline.stream(files, reindex=True)
        while True:
            r = next(out)
            if r is None or not hasattr(r, "channel"):
                continue
            if r.channel == "index":
                status = r.content.get("status")
                fname = r.content.get("file_name", "")
                msg = r.content.get("message", "")
                fmt_stat["files_detail"].append({"file": fname, "status": status, "message": msg})
                if status == "success":
                    fmt_stat["success"] += 1
                elif status == "failed":
                    fmt_stat["failed"] += 1
                    fmt_stat["errors"].append(f"{fname}: {msg}")
    except StopIteration as e:
        results, errors, docs = e.value
        for i, err in enumerate(errors):
            if err:
                fname = Path(files[i]).name if i < len(files) else f"file{i}"
                fmt_stat["errors"].append(f"{fname}: {err}")
        file_ids = [r for r in results if r]
    except Exception as e:  # noqa: BLE001
        fmt_stat["errors"].append(f"format {fmt} aborted: {type(e).__name__}: {e}")
    per_fmt_chunks, total_chunks = count_chunks(index, file_ids)
    fmt_stat["chunks"] = total_chunks
    elapsed = round(time.perf_counter() - t0, 1)
    result = {
        "format": fmt,
        "stat": fmt_stat,
        "file_ids": file_ids,
        "chunks_by_fmt": per_fmt_chunks,
        "elapsed_sec": elapsed,
        "vectorstore_path": flowsettings.KH_VECTORSTORE.get("path"),
        "docstore_path": flowsettings.KH_DOCSTORE.get("path"),
    }
    (OUT / f"fmt-{fmt}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[INDEX] format={fmt} done: success={fmt_stat['success']} failed={fmt_stat['failed']} chunks={total_chunks} elapsed={elapsed}s")
    return result


def write_report_skeleton(stats, report_path=None):
    report_path = report_path or REPORT_PATH
    lines = [
        "# Step3a 基线快照（before）",
        "",
        f"> 生成时间：{stats['indexed_at']}",
        "",
        "## 索引统计",
        "",
        "| 格式 | 文件数 | 成功 | 失败 | chunk 数 | 备注 |",
        "|---|---|---|---|---|---|",
    ]
    for fmt in FORMATS:
        s = stats["per_format"].get(fmt)
        if s is None:
            lines.append(f"| {fmt} | ? | ? | ? | ? | 子进程崩溃或未生成 stats |")
            continue
        note = "; ".join(s["errors"][:2]) or "-"
        lines.append(f"| {fmt} | {s['files']} | {s['success']} | {s['failed']} | {s['chunks']} | {note[:120]} |")
    lines += [
        f"| **合计** | **{stats['total_files']}** | | | **{stats['total_chunks']}** | |",
        "",
        f"- 索引总耗时：{stats['elapsed_sec']} 秒（各格式子进程耗时之和）",
        f"- Embedding：{stats['embedding']}",
        f"- Chroma 持久化路径：`{stats['vectorstore_path']}`",
        f"- Docstore 路径：`{stats['docstore_path']}`",
        "",
        "## 探针查询（10 条）",
        "",
        "| id | 类型 | 查询 | top3 命中 | 期望文档 | 命中质量 | 回答摘要 |",
        "|---|---|---|---|---|---|---|",
        "",
        "## 已知问题",
        "",
        "- 待填充",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_probe(settings, retrievers, doc_ids, probe, out_path):
    line = {
        "id": probe["id"], "type": probe["type"], "query": probe["query"],
        "expect": probe["expect"], "trap_doc": probe.get("trap_doc"), "note": probe.get("note", ""),
        "top3": [], "hit_expect": False, "answer": "", "info_panel_len": 0,
        "retrieval_sec": None,
        "ts": datetime.now().isoformat(timespec="seconds"),
    }
    log(f"[PROBE] {probe['id']} query={probe['query']}")
    t0 = time.perf_counter()
    try:
        docs = retrievers[0].run(probe["query"], doc_ids)
    except Exception as e:  # noqa: BLE001
        line["retrieval_error"] = f"{type(e).__name__}: {e}"
        docs = []
    line["retrieval_sec"] = round(time.perf_counter() - t0, 4)
    line["rerank_sec"] = getattr(retrievers[0], "last_rerank_sec", None)
    for d in docs[:3]:
        meta = d.metadata or {}
        line["top3"].append({
            "chunk_id": d.doc_id,
            "file_id": meta.get("file_id"),
            "file_name": meta.get("file_name"),
            "score": getattr(d, "score", None),
        })
    hit_ids = [t["file_id"] for t in line["top3"] if t.get("file_id")]
    line["hit_expect"] = any(e in hit_ids for e in probe["expect"])

    state = {"app": {}, "pipeline": {}}
    qa = reasonings["simple"].get_pipeline(settings, state, retrievers)
    chat_text, info_text = "", ""
    stream = qa.stream(probe["query"], conv_id=f"step3-{probe['id']}", history=[])
    try:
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
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
        f.flush()
    log(f"[PROBE] {probe['id']} hit_expect={line['hit_expect']} top3={hit_ids} answer_len={len(chat_text)} t={line['retrieval_sec']}s")
    return line


def patch_langdetect_lite():
    """Runtime patch (our runner only, libs untouched): use fast_langdetect's bundled
    lite model (lid.176.ftz, 938KB) instead of downloading lid.176.bin (125MB,
    dl.fbaipublicfiles.com is throttled to ~20KB/s in this sandbox)."""
    import fast_langdetect.infer as fli
    _cfg = fli.LangDetectConfig(model="lite")
    fli._default_detector = fli.LangDetector(_cfg)
    log("[PATCH] fast_langdetect -> lite model (bundled lid.176.ftz)")


def probes_mode():
    patch_langdetect_lite()
    stats = {
        "indexed_at": datetime.now().isoformat(timespec="seconds"),
        "embedding": "fastembed BAAI/bge-small-zh-v1.5 (local ONNX)",
        "per_format": {},
        "total_files": 0,
        "total_chunks": 0,
        "elapsed_sec": 0,
        "vectorstore_path": flowsettings.KH_VECTORSTORE.get("path"),
        "docstore_path": flowsettings.KH_DOCSTORE.get("path"),
        "file_ids": [],
    }
    files_by_fmt = collect_files()
    for fmt in FORMATS:
        p = OUT / f"fmt-{fmt}.json"
        stats["total_files"] += len(files_by_fmt.get(fmt, []))
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        stats["per_format"][fmt] = r["stat"]
        stats["total_chunks"] += r["stat"]["chunks"]
        stats["elapsed_sec"] += r["elapsed_sec"]
        stats["file_ids"].extend(r["file_ids"])
    stats["elapsed_sec"] = round(stats["elapsed_sec"], 1)
    report_path = Path(os.environ.get("STEP3_REPORT_OUT", str(REPORT_PATH)))
    out_path = Path(os.environ.get("STEP3_PROBES_OUT", str(PROBES_PATH)))
    write_report_skeleton(stats, report_path)

    if not stats["file_ids"]:
        log("[PROBES] no indexed files, aborting probe phase")
        return
    app = App()
    settings = app.default_settings.flatten()
    index = app.index_manager.indices[0]
    index._selector_ui = FileSelector(app, index)

    # Step3c: runtime registration of the custom ONNX reranker (existing DB already
    # seeded with cohere, so flowsettings seeding alone is not enough on old stores).
    if "onnx_bge" in getattr(flowsettings, "KH_RERANKINGS", {}):
        from ktem.rerankings.manager import reranking_models_manager as rmm

        spec = flowsettings.KH_RERANKINGS["onnx_bge"]["spec"]
        info = rmm.info()
        if "onnx_bge" not in info:
            rmm.add("onnx_bge", spec, default=True)
            log("[RERANK] registered onnx_bge as default")
        elif not info["onnx_bge"]["default"]:
            rmm.update("onnx_bge", spec, default=True)
            log("[RERANK] set onnx_bge as default")
        else:
            log("[RERANK] onnx_bge already default")

    retrievers = index.get_retriever_pipelines(settings, "default", ["select", stats["file_ids"], "default"])
    log(f"[PROBES] retrievers={[type(r).__name__ for r in retrievers]} ids={len(stats['file_ids'])}")

    if out_path.exists():
        out_path.unlink()
    summaries = [run_probe(settings, retrievers, stats["file_ids"], p, out_path) for p in PROBES]

    rows = []
    for line in summaries:
        top = ", ".join(t["file_id"] or "-" for t in line["top3"])
        rows.append(
            f"| {line['id']} | {line['type']} | {line['query'][:34]} | {top[:60]} | "
            f"{'/'.join(line['expect'])} | {'✅' if line['hit_expect'] else '❌'} | "
            f"{line['answer'][:80].replace(chr(10), ' ')} |"
        )
    report = report_path.read_text(encoding="utf-8")
    report = report.replace(
        "| id | 类型 | 查询 | top3 命中 | 期望文档 | 命中质量 | 回答摘要 |",
        "| id | 类型 | 查询 | top3 命中 | 期望文档 | 命中质量 | 回答摘要 |\n" + "\n".join(rows),
    )
    report_path.write_text(report, encoding="utf-8")
    log(f"[DONE] probes={len(summaries)} report={report_path} jsonl={out_path}")


def orchestrate():
    log(f"[ORCH] python={sys.executable}")
    for fmt in FORMATS:
        env = dict(os.environ)
        env["STEP3_FMT"] = fmt
        env["PYTHONUTF8"] = "1"
        r = subprocess.run([sys.executable, str(__file__)], env=env, cwd=str(REPO_ROOT))
        log(f"[ORCH] format={fmt} exit={r.returncode}")
    env = dict(os.environ)
    env["STEP3_PROBES"] = "1"
    env["PYTHONUTF8"] = "1"
    r = subprocess.run([sys.executable, str(__file__)], env=env, cwd=str(REPO_ROOT))
    log(f"[ORCH] probes exit={r.returncode}")


def main():
    fmt = os.environ.get("STEP3_FMT")
    if fmt:
        files = collect_files().get(fmt, [])
        index_format(fmt, files)
        return
    if os.environ.get("STEP3_PROBES"):
        probes_mode()
        return
    orchestrate()


if __name__ == "__main__":
    main()
