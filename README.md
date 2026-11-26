# 求职知识库问答助手

基于 [Cinnamon/kotaemon](https://github.com/Cinnamon/kotaemon) 扩展的中文求职 RAG 项目，包含 Gradio 界面、FastAPI 服务及 71 篇仿真文档。

| 模块 | 实现 |
| --- | --- |
| 文档解析 | Markdown、HTML、PDF 和 [DOCX 解析器](custom/docx_reader.py) |
| 召回与排序 | [字符 bigram BM25 与向量召回](custom/hybrid_retriever.py)，RRF 融合及 [ONNX 重排](custom/onnx_reranker.py) |
| 生成与溯源 | 行内来源标记及[引用调用配置](libs/kotaemon/kotaemon/indices/qa/citation.py) |
| Web 与接口 | Gradio、[FastAPI](api/main.py)，提供 `/health` 与 `/ask` |
| 实验 | [标题结构切分](custom/structure_splitter.py)及可选的 [LightRAG 图谱构建](scripts/step3/step3-graphrag.py) |

## 离线评测

在同一份 [40 题评测集](scripts/step4/golden-set.jsonl)上，至少一个目标文档进入前三的题数由 30 道增至 39 道（75.0% → 97.5%）。检索对照使用默认向量检索与 RRF 融合加 ONNX 重排，结果见 [retrieval-metrics.json](scripts/step4/retrieval-metrics.json)。此前抽取其中 15 题做生成评测，LLM 盲评的忠实度均分为 5.0/5，正确性均分为 4.87/5。

## 环境和入口

沿用上游的 [安装指南](https://cinnamon.github.io/kotaemon/)。本地实验使用 Python 3.11，按 `uv.lock` 和两个库的 `pyproject.toml` 管理依赖。配置样例为 [待填的环境变量](.env.example)。本地配置、模型权重和索引由使用者单独准备。

- [app.py](app.py) 是 Gradio 应用入口。
- [scripts/start-api.ps1](scripts/start-api.ps1) 启动本地 FastAPI 服务。
- [scripts/step3](scripts/step3) 包含入库、重排模型下载、结构化切分和图谱脚本。主检索对照需要先建立基础索引，结构切分对照还需要生成对应的索引和映射。
- [scripts/step4](scripts/step4) 包含检索评测和生成评测脚本。生成、引用和裁判流程使用本地配置的模型服务，按需执行。

## 上游与许可

上游基线为 [kotaemon @ 9ad3e4e](https://github.com/Cinnamon/kotaemon/commit/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9)，沿用 [Apache 2.0 许可](LICENSE.txt)。本仓库为独立维护的项目快照，保留上游版权与许可，主要扩展位于 `custom/`、`api/`、`flowsettings.py`、引用组件、`corpus/` 和评测脚本。
