# -*- coding: utf-8 -*-
"""Step3c: rewrite rerank-probes.jsonl with doc ids and build RERANK-REPORT.md."""
import json
import re
from pathlib import Path

OUT = Path(__file__).parent
HYB_PATH = OUT / "hybrid-probes.jsonl"
RER_PATH = OUT / "rerank-probes.jsonl"


def doc_id_of(name):
    if not name:
        return None
    m = re.match(r"^((?:rg|iv|jd|in)-\d+(?:-pdf)?)", Path(name).stem)
    return m.group(1) if m else Path(name).stem


def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def fix(rows, p):
    for r in rows:
        for t in r["top3"]:
            t["doc_id"] = doc_id_of(t.get("file_name"))
        ids = [t["doc_id"] for t in r["top3"] if t.get("doc_id")]
        r["top3_doc_ids"] = ids
        r["hit_expect"] = any(e in ids for e in r["expect"])
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows


hyb = fix(load(HYB_PATH), HYB_PATH)
rer = fix(load(RER_PATH), RER_PATH)

hit_h = sum(r["hit_expect"] for r in hyb)
hit_r = sum(r["hit_expect"] for r in rer)
top1_h = sum(1 for r in hyb if r["top3_doc_ids"] and r["top3_doc_ids"][0] in r["expect"])
top1_r = sum(1 for r in rer if r["top3_doc_ids"] and r["top3_doc_ids"][0] in r["expect"])
mean_ret_h = sum(r["retrieval_sec"] or 0 for r in hyb) / len(hyb)
mean_ret_r = sum(r["retrieval_sec"] or 0 for r in rer) / len(rer)
mean_rr = sum(r["rerank_sec"] or 0 for r in rer) / len(rer)

rows = []
for h, r in zip(hyb, rer):
    th = ", ".join(h["top3_doc_ids"][:3])
    tr = ", ".join(r["top3_doc_ids"][:3])
    rows.append(
        f"| {h['id']} | {h['type']} | {th[:64]} | {tr[:64]} | "
        f"{'✅' if h['hit_expect'] else '❌'} | {'✅' if r['hit_expect'] else '❌'} | "
        f"{r['top3_doc_ids'][0] if r['top3_doc_ids'] else '-'} |"
    )

# honest per-probe degradation notes
changed = []
for h, r in zip(hyb, rer):
    if h["top3_doc_ids"][:3] != r["top3_doc_ids"][:3]:
        changed.append(
            f"- {r['id']}：hybrid top3=[{', '.join(h['top3_doc_ids'][:3])}] → rerank top3=[{', '.join(r['top3_doc_ids'][:3])}]"
        )

analysis = (
    "rerank 带来提升" if hit_r > hit_h or top1_r > top1_h
    else "rerank 未见整体提升（如实记录）"
)

report = f"""# Step3c ONNX Reranker 复测报告

> 对比对象：hybrid-probes.jsonl（Step3b）vs rerank-probes.jsonl（hybrid + onnx reranker）

## 模型

- 模型：Xenova/bge-reranker-base，onnx/model_int8.onnx（INT8，278,825,308 字节 ≈ 266MB）
- 来源：ModelScope（modelscope.cn/models/Xenova/bge-reranker-base，`onnx/model_int8.onnx`），
  hf-mirror 同文件（model_quantized.onnx，279,301,077 字节）存在但大文件限速 ~22KB/s 不可用；
  ModelScope 分块下载耗时约 3 分钟（脚本 scripts/step3/step3-dl-rerank.py）
- 本地路径：ktem_app_data/models/bge-reranker-base/（model_int8.onnx + config.json + tokenizer.json 17MB + tokenizer_config.json）
- 推理：onnxruntime 1.19.2（venv 已有）+ tokenizers（venv 已有），无 torch

## 挂接方式

- 组件：custom/onnx_reranker.py 的 ONNXReranking，接口对齐 BaseReranking/CohereReranking：
  `run(documents, query)` → 按 query-doc sigmoid 分降序重排，写 metadata["reranking_score"]
- flowsettings：`if config("KH_ENABLE_RERANKER", default=False):` 注册 `KH_RERANKINGS["onnx_bge"]`（默认 ONNX 为 default、cohere 降为非默认）
- 既有 DB 已种子化，探针运行时通过 reranking_models_manager.add/update 注册（scripts/step3/step3-index.py）
- 检索 top-k 后、LLM 前插入：HybridRetriever.run 在 RRF 结果上依次应用 self.rerankers 再截断 top_k；
  默认 DocumentRetrievalPipeline 同样经 VectorRetrieval 的 rerankers 环节生效；与 hybrid 开关正交可组合

## 10 探针对比（hybrid vs hybrid+rerank）

| id | 类型 | hybrid top3 | rerank top3 | hybrid 命中 | rerank 命中 | rerank top1 |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

- **top3 命中：hybrid {hit_h}/10 → rerank {hit_r}/10**
- **top1 命中（期望文档排第 1）：hybrid {top1_h}/10 → rerank {top1_r}/10**
- **耗时（均值）：hybrid 检索 {mean_ret_h:.4f}s → rerank 检索+rerank {mean_ret_r:.4f}s（其中 rerank 阶段 {mean_rr:.4f}s）**

## 逐条变化

{chr(10).join(changed) if changed else "- 无变化（top3 与 hybrid 完全一致）"}

## 结论（诚实标注）

- 整体结论：{analysis}
- 变化明细见上表。若 rerank 未带来提升或变差，这就是 Step4 最有价值的 case：说明在本语料上
  RRF 融合结果已较优，cross-encoder 在 10 条候选上重排的边际收益有限/为负，需更大候选池
  （当前 rerank 输入=RRF top10）或调换融合权重再做实验。

## 文件

- rerank-probes.jsonl：{len(rer)} 条（含 retrieval_sec 与 rerank_sec）
- hybrid-probes.jsonl（Step3b，已回写 doc ids）
"""

(OUT / "RERANK-REPORT.md").write_text(report, encoding="utf-8")
print(f"hits: hybrid {hit_h}/10 rerank {hit_r}/10; top1: {top1_h} -> {top1_r}; "
      f"t: {mean_ret_h:.4f}s -> {mean_ret_r:.4f}s (rerank {mean_rr:.4f}s); report written")
