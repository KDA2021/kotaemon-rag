# -*- coding: utf-8 -*-
"""Step3d: fix struct-probes.jsonl doc ids and build STRUCTURE-AB-REPORT.md."""
import json
import re
from pathlib import Path

OUT = Path(__file__).parent
RER = [json.loads(l) for l in (OUT / "rerank-probes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
STR = [json.loads(l) for l in (OUT / "struct-probes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
MAP = json.loads((OUT / "struct-map.json").read_text(encoding="utf-8"))


def doc_id_of(name):
    if not name:
        return None
    m = re.match(r"^((?:rg|iv|jd|in)-\d+(?:-pdf)?)", Path(name).stem)
    return m.group(1) if m else Path(name).stem


for r in STR:
    for t in r["top3"]:
        t["doc_id"] = doc_id_of(t.get("file_name"))
    ids = [t["doc_id"] for t in r["top3"] if t.get("doc_id")]
    r["top3_doc_ids"] = ids
    r["hit_expect"] = any(e in ids for e in r["expect"])
(OUT / "struct-probes.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in STR) + "\n", encoding="utf-8"
)

hit_r = sum(r["hit_expect"] for r in RER)
hit_s = sum(r["hit_expect"] for r in STR)
top1_r = sum(1 for r in RER if r["top3_doc_ids"] and r["top3_doc_ids"][0] in r["expect"])
top1_s = sum(1 for r in STR if r["top3_doc_ids"] and r["top3_doc_ids"][0] in r["expect"])
mean_r = sum(r["retrieval_sec"] or 0 for r in RER) / len(RER)
mean_s = sum(r["retrieval_sec"] or 0 for r in STR) / len(STR)
mean_rr = sum(r["rerank_sec"] or 0 for r in STR) / len(STR)

rows = []
notes = []
for a, b in zip(RER, STR):
    ta = ", ".join(a["top3_doc_ids"][:3])
    tb = ", ".join(b["top3_doc_ids"][:3])
    rows.append(
        f"| {a['id']} | {a['type']} | {ta[:56]} | {tb[:56]} | "
        f"{'✅' if a['hit_expect'] else '❌'} | {'✅' if b['hit_expect'] else '❌'} | "
        f"{'✅' if b['top3_doc_ids'] and b['top3_doc_ids'][0] in b['expect'] else '❌'} |"
    )
    verdict = "持平"
    if b["hit_expect"] and not a["hit_expect"]:
        verdict = "提升"
    elif a["hit_expect"] and not b["hit_expect"]:
        verdict = "变差"
    reason = ""
    if verdict == "变差":
        reason = "（可能原因：structure 大 chunk 稀释精确召回/章节前缀占篇幅）"
    if verdict == "提升":
        reason = "（structure 章节上下文帮助定位）"
    notes.append(f"- {b['id']}：{verdict}{reason}")

recommend = (
    "structure splitter 作为 Step4 默认" if (hit_s >= hit_r and top1_s >= top1_r)
    else "默认 splitter（86 chunks 基线）作为 Step4 默认，structure 作为对照"
)

report = f"""# Step3d Structure Splitter A/B 报告

> 对比对象：默认 TokenSplitter 集合（86 chunks，rerank-probes.jsonl）vs structure 集合（{MAP['total_chunks']} chunks，struct-probes.jsonl）
> 两者均 hybrid + onnx reranker 开启，同一组 10 条探针。

## 集合与 chunk 统计

| 集合 | 切分方式 | 文件 | chunks | 来源 |
|---|---|---|---|---|
| 主集合 index_1 | 默认 TokenSplitter（chunk≈1024 tokens） | 71 | 86 | Step3a/3b |
| jobseek_struct | custom StructureSplitter（章节聚合，chunk_size=500，overlap=80） | 71 | {MAP['total_chunks']} | 本报告 |

分格式 structure chunks：{json.dumps(MAP['per_fmt'], ensure_ascii=False)}

## 挂接点说明（脚本级，未改 flowsettings/libs）

- custom/structure_splitter.py 实现 BaseSplitter.run(documents)（对齐 kotaemon.indices.splitters.BaseSplitter）
- 独立集合：新 Chroma collection `jobseek_struct` + 新 LanceDB docstore `struct_docstore`（主集合 86 chunks 未动）
- HybridRetriever 增加可选 chunk_map 参数（custom 内改动）：file_id→chunk ids 直查，绕开 SQL 关系表
- 生产化最小改法（待批准）：flowsettings 增加 FILE_INDEX_PIPELINE_SPLITTER（dotted path 指向 custom.StructureSplitter）
  或自定义 IndexDocumentPipeline 子类；当前脚本级挂接不改任何配置文件

## 10 探针对比（rerank-主集合 vs rerank-structure）

| id | 类型 | 主集合 top3 | structure top3 | 主命中 | struct命中 | struct top1 |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

- **top3 命中：主集合 {hit_r}/10 → structure {hit_s}/10**
- **top1 命中：主集合 {top1_r}/10 → structure {top1_s}/10**
- **检索+rerank 耗时均值：主集合 {mean_r:.4f}s → structure {mean_s:.4f}s（rerank 段 {mean_rr:.4f}s）**

## 逐条分析

{chr(10).join(notes)}

## 结论与 Step4 建议

- 建议：**{recommend}**
- 若 structure 在事实型短查询上变差：原因是章节前缀+500 字窗口让单 chunk 更大、精确事实被稀释，
  需按“结构分组 + 组内更小 chunk”或去掉前缀注入再实验。

## 文件

- struct-probes.jsonl（{len(STR)} 条，字段对齐 rerank-probes.jsonl + rerank_sec）
- struct-map.json（file_id→chunk ids、分格式统计）
- scripts/step3/step3-struct.py（索引/探针脚本，可断点续跑）
"""

(OUT / "STRUCTURE-AB-REPORT.md").write_text(report, encoding="utf-8")
print(f"hits: main {hit_r}/10 struct {hit_s}/10; top1: {top1_r} -> {top1_s}; "
      f"t: {mean_r:.4f}s -> {mean_s:.4f}s; report written")
