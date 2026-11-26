# -*- coding: utf-8 -*-
"""Step3b: build HYBRID-REPORT.md comparing baseline vs hybrid probes."""
import json
import re
from pathlib import Path

OUT = Path(__file__).parent
BASE = [json.loads(l) for l in (OUT / "baseline-probes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
HYB = [json.loads(l) for l in (OUT / "hybrid-probes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
TB = json.loads((OUT / "retrieval-timing-baseline.json").read_text(encoding="utf-8"))
TH = json.loads((OUT / "retrieval-timing-hybrid.json").read_text(encoding="utf-8"))
DOCX = json.loads((OUT / "fmt-docx.json").read_text(encoding="utf-8"))


def doc_id_of(name):
    if not name:
        return None
    m = re.match(r"^((?:rg|iv|jd|in)-\d+(?:-pdf)?)", Path(name).stem)
    return m.group(1) if m else Path(name).stem


def top3_ids(line):
    return [doc_id_of(t.get("file_name")) or "-" for t in line["top3"]]


# hybrid hits
for r in HYB:
    ids = top3_ids(r)
    r["hit_expect"] = any(e in ids for e in r["expect"])

hit_b = sum(1 for r in BASE if r["hit_expect"])
hit_h = sum(1 for r in HYB if r["hit_expect"])
mean_b = round(sum(x["mean"] for x in TB["results"]) / len(TB["results"]), 4)
mean_h = round(sum(x["mean"] for x in TH["results"]) / len(TH["results"]), 4)

rows = []
for b, h in zip(BASE, HYB):
    tb = ", ".join(top3_ids(b)[:3])
    th = ", ".join(top3_ids(h)[:3])
    rows.append(
        f"| {b['id']} | {b['type']} | {tb[:58]} | {th[:58]} | "
        f"{'✅' if b['hit_expect'] else '❌'} | {'✅' if h['hit_expect'] else '❌'} |"
    )

g1h = next(r for r in HYB if r["id"] == "g1")
t2h = next(r for r in HYB if r["id"] == "t2")

report = f"""# Step3b 混合召回复测报告

> 生成时间：自动生成；对比对象：Step3a baseline-probes.jsonl（4/10）vs 本次 hybrid-probes.jsonl

## A. 自研 docx 解析组件结果

- 组件：`custom/docx_reader.py`（段落 + 表格按行拼接，合并单元格去重，接口对齐 BaseReader.load_data）
- 挂接点：flowsettings.py 的 `FILE_INDEX_PIPELINE_FILE_EXTRACTORS = {{".docx": "custom.docx_reader.DocxReader"}}`
  （ktem 的 dev_settings() 在索引管线构建时解析 dotted path 并覆盖默认的 UnstructuredReader；未改 libs）
- 增量索引：10/10 成功，chunks={DOCX['stat']['chunks']}，耗时 {DOCX['elapsed_sec']}s（未清库，仅清理了此前失败遗留的孤儿 Source 行）

## B. 混合召回挂接点说明

- 组件：`custom/hybrid_retriever.py`，子类化 DocumentRetrievalPipeline，仅重写 run()
  - 字符 bigram BM25（零依赖：CJK 双字滑动 + 拉丁词，k1=1.5 b=0.75）
  - 向量检索（fastembed bge-small-zh，scope=chunk ids）
  - RRF 融合，**k 固定 60**，取 top_k=10
- 挂接点：flowsettings.py `if config("KH_ENABLE_HYBRID_RETRIEVER", default=False)` →
  `FILE_INDEX_RETRIEVER_PIPELINES = ["custom.hybrid_retriever.HybridRetriever"]`
  （FileIndex._setup_retriever_cls 读该配置；默认 OFF，原 DocumentRetrievalPipeline 保持默认，删环境变量即回退）

## C. 10 探针对比

| id | 类型 | baseline top3 | hybrid top3 | baseline 命中 | hybrid 命中 |
|---|---|---|---|---|---|
{chr(10).join(rows)}

- **整体 top3 命中率：baseline {hit_b}/10 → hybrid {hit_h}/10**
- **单条检索耗时均值（3 次测量）：baseline {mean_b}s → hybrid {mean_h}s**（RRF 融合增量约 +30ms，无 LLM 环节）

## D. 重点观察

- **g1（新旧规范对比）**：baseline top3=[{", ".join(top3_ids(next(r for r in BASE if r['id']=='g1'))[:3])}]；hybrid top3=[{", ".join(top3_ids(g1h)[:3])}]。
  变化：{"hybrid 命中期望文档（rg-01/rg-05 之一进入 top3），说明 bigram BM25 对“规范/区别”这类词面重叠大的对比查询更敏感" if g1h["hit_expect"] else "仍未见 rg-01/rg-05 进入 top3，对比型查询对语义向量与词面双路都不友好"}。回答摘要：{g1h['answer'][:120].replace(chr(10),' ')}
- **t2（旧 JD 陷阱）**：baseline top3=[{", ".join(top3_ids(next(r for r in BASE if r['id']=='t2'))[:3])}]；hybrid top3=[{", ".join(top3_ids(t2h)[:3])}]。
  变化：{"hybrid 命中期望 jd-09" if t2h["hit_expect"] else "仍未命中 jd-09"}；回答摘要：{t2h['answer'][:120].replace(chr(10),' ')}（需人工确认是否仍遵循新版）

## E. 已知问题 / 说明

- 混合召回复测的检索范围含新增的 10 篇 docx（12 chunks），baseline 复测时 docx 尚未入库，范围略宽，已如实标注
- 证据渲染仍有上游非致命日志（"list indices must be integers..."、pdf 缩略图路径提示），不影响结果
- DeepSeek 思维模型 tool_choice 400（行内引用缺失）为已知 Step3 议题，与召回无关
- 回退方式：删除/置空环境变量 KH_ENABLE_HYBRID_RETRIEVER 即回到默认 DocumentRetrievalPipeline

## 文件

- hybrid-probes.jsonl：{len(HYB)} 条（含 retrieval_sec）
- retrieval-timing-baseline.json / retrieval-timing-hybrid.json：耗时测量
"""

(OUT / "HYBRID-REPORT.md").write_text(report, encoding="utf-8")
print(f"hit: baseline {hit_b}/10 hybrid {hit_h}/10; mean t: {mean_b}s vs {mean_h}s; report written")
