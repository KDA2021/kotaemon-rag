# -*- coding: utf-8 -*-
"""Step3f: inline citation fix validation (path b: disable thinking via extra_body).

Runs 3 probes (t1/p1/g1) through hybrid+rerank with the openai LLM pool spec updated
to include extra_body={"thinking": {"type": "disabled"}}. Records whether [n] inline
citation marks appear in the answer.
"""
import json
import os
import re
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

OUT = REPO_ROOT / "scripts" / "step3"
PROBES_PATH = OUT / "citation-probes.jsonl"

PROBES = [
    {"id": "t1", "query": "简历上需要填写年龄和婚姻状况吗？"},
    {"id": "p1", "query": "云帆科技后端开发工程师岗位的薪资范围是多少？"},
    {"id": "g1", "query": "2026 年最新简历规范与旧版简历规范的主要区别有哪些？"},
]


def log(msg):
    print(msg, flush=True)


def main():
    app = App()
    settings = app.default_settings.flatten()
    # [n] inline marks are produced by AnswerWithInlineCitation (highlight_citation=inline)
    settings["reasoning.options.simple.highlight_citation"] = "inline"
    index = app.index_manager.indices[0]
    index._selector_ui = FileSelector(app, index)

    # citation fix is applied at call level by the [CUSTOM-P3f] patch in
    # kotaemon.indices.qa.citation (extra_body thinking disabled), no pool update needed
    log("[CITATION] citation.py patch active: KH_CITATION_TOOL_CHOICE=%s DISABLE_THINKING=%s"
        % (os.environ.get("KH_CITATION_TOOL_CHOICE", "required"), os.environ.get("KH_CITATION_DISABLE_THINKING", "1")))

    # rerank registration + hybrid retrievers (main collection)
    main_ids = []
    for p in sorted(OUT.glob("fmt-*.json")):
        main_ids.extend(json.loads(p.read_text(encoding="utf-8"))["file_ids"])
    if "onnx_bge" in getattr(flowsettings, "KH_RERANKINGS", {}):
        from ktem.rerankings.manager import reranking_models_manager as rmm

        rspec = flowsettings.KH_RERANKINGS["onnx_bge"]["spec"]
        info = rmm.info()
        if "onnx_bge" not in info:
            rmm.add("onnx_bge", rspec, default=True)
        elif not info["onnx_bge"]["default"]:
            rmm.update("onnx_bge", rspec, default=True)
    retrievers = index.get_retriever_pipelines(settings, "default", ["select", main_ids, "default"])
    log(f"[CITATION] retrievers={[type(r).__name__ for r in retrievers]}")

    if PROBES_PATH.exists():
        PROBES_PATH.unlink()
    for q in PROBES:
        state = {"app": {}, "pipeline": {}}
        qa = reasonings["simple"].get_pipeline(settings, state, retrievers)
        chat_text, info_text = "", ""
        t0 = time.perf_counter()
        try:
            stream = qa.stream(q["query"], conv_id=f"citation-{q['id']}", history=[])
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
        secs = round(time.perf_counter() - t0, 2)
        marks = re.findall(r"\[\d+\]", chat_text)
        row = {
            "id": q["id"], "mode": "hybrid+rerank+thinking-off", "query": q["query"],
            "answer": chat_text.strip(),
            "inline_citation_marks": len(marks),
            "marks_sample": marks[:10],
            "evidence_len": len(info_text.strip()),
            "sec": secs,
            "note": "global openai spec + extra_body thinking disabled (path b)",
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        with PROBES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        log(f"[PROBE] {q['id']} marks={len(marks)} sample={marks[:5]} sec={secs} ans_len={len(chat_text)}")
    log(f"[DONE] {PROBES_PATH}")


if __name__ == "__main__":
    main()
