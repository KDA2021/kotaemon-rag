# -*- coding: utf-8 -*-
"""Measure retrieval latency only (no LLM) for the 10 probes under the active retriever.

Usage:
  .venv python scripts/step3/step3-timing.py            # default pipeline (baseline)
  $env:KH_ENABLE_HYBRID_RETRIEVER='true'; ... same      # hybrid retriever
Output: scripts/step3/retrieval-timing.json (overwritten per run; pass TIMING_OUT to keep both)
"""
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from theflow.settings import settings as flowsettings  # noqa: E402
from ktem.main import App  # noqa: E402
from ktem.index.file.ui import FileSelector  # noqa: E402

QUERIES = [
    "云帆科技后端开发工程师岗位的薪资范围是多少？",
    "投递简历时文件名的推荐格式是什么？",
    "面试后的感谢信应该在什么时间发送？",
    "极昼游戏招聘的游戏策划岗位月薪区间是多少？",
    "2026 年 AI 岗位占全部技术岗的比例是多少？",
    "2026 年最新简历规范与旧版简历规范的主要区别有哪些？",
    "六大行业中，研发技术岗位薪酬最高的是哪个行业？",
    "2026 届秋招产品经理岗位的面试流程包含哪些环节？",
    "简历上需要填写年龄和婚姻状况吗？",
    "星图科技数据分析师岗位现在的薪资是多少？",
]


def main():
    out = Path(os.environ.get("TIMING_OUT", str(Path(__file__).parent / "retrieval-timing.json")))
    app = App()
    settings = app.default_settings.flatten()
    index = app.index_manager.indices[0]
    index._selector_ui = FileSelector(app, index)
    ids = []
    for p in sorted((Path(__file__).parent).glob("fmt-*.json")):
        ids.extend(json.loads(p.read_text(encoding="utf-8"))["file_ids"])
    retrievers = index.get_retriever_pipelines(settings, "default", ["select", ids, "default"])
    rname = type(retrievers[0]).__name__
    results = []
    for q in QUERIES:
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            retrievers[0].run(q, ids)
            ts.append(round(time.perf_counter() - t0, 4))
        results.append({"query": q[:30], "times": ts, "mean": round(sum(ts) / 3, 4)})
        print(rname, q[:24], ts, flush=True)
    out.write_text(json.dumps({"retriever": rname, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
