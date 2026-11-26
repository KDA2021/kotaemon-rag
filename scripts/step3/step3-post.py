# -*- coding: utf-8 -*-
"""Step3a post-processing: map top3 file_name -> corpus doc id, recompute hit, rewrite jsonl + report table."""
import json
import re
from pathlib import Path

OUT = Path(__file__).parent
PROBES_PATH = OUT / "baseline-probes.jsonl"
REPORT_PATH = OUT / "BASELINE-SNAPSHOT.md"


def doc_id_of(name):
    if not name:
        return None
    m = re.match(r"^((?:rg|iv|jd|in)-\d+(?:-pdf)?)", Path(name).stem)
    return m.group(1) if m else Path(name).stem


def main():
    rows = [json.loads(l) for l in PROBES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        for t in r["top3"]:
            t["doc_id"] = doc_id_of(t.get("file_name"))
        hit_ids = [t["doc_id"] for t in r["top3"] if t.get("doc_id")]
        r["hit_expect"] = any(e in hit_ids for e in r["expect"])
        r["top3_doc_ids"] = hit_ids
    PROBES_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    hit_n = sum(1 for r in rows if r["hit_expect"])
    table_rows = []
    for r in rows:
        top = ", ".join(t["doc_id"] or "-" for t in r["top3"])
        table_rows.append(
            f"| {r['id']} | {r['type']} | {r['query'][:34]} | {top[:70]} | "
            f"{'/'.join(r['expect'])} | {'✅' if r['hit_expect'] else '❌'} | "
            f"{r['answer'][:90].replace(chr(10), ' ')} |"
        )
    report = REPORT_PATH.read_text(encoding="utf-8")
    # replace the previous probe rows (between header line and next section) with new ones
    header = "| id | 类型 | 查询 | top3 命中 | 期望文档 | 命中质量 | 回答摘要 |"
    idx = report.find(header)
    if idx >= 0:
        head = report[: idx + len(header)]
        tail = report[idx + len(header):]
        next_section = tail.find("\n## ")
        tail = tail[next_section:]
        report = head + "\n" + "\n".join(table_rows) + "\n" + f"\n- top3 命中期望文档：{hit_n}/10（回答正确率见下方人工核对）\n" + tail
    report = report.replace(
        "- 待填充",
        f"- docx 10 篇全部失败：默认 loader 是 UnstructuredReader，需 unstructured 依赖（按 Step3a 要求不现场补装大依赖）\n"
        f"- 检索 top3 排序弱于证据集：多条第目 top3 未含期望文档，但 LLM 回答来自扩展证据集、多数仍正确（详见探针表）\n"
        f"- g1 对比型问题只检索到新版规范，旧版 rg-05 未进证据集，模型如实回答“上下文只有新版”→ 对比型查询需改进检索\n"
        f"- 证据渲染日志出现“list indices must be integers or slices, not str”与“Document is not pdf”（pdf 缩略图路径处理，非致命，不影响回答与证据文本）\n"
        f"- fast_langdetect 默认要下载 lid.176.bin（125MB，fbaipublicfiles 被限速 ~20KB/s）；本脚本运行时 patch 为自带的 lite 模型（lid.176.ftz，938KB），未改任何 libs 文件\n"
        f"- 重建基线前清空了 ktem_app_data/user_data 下的 sql.db/vectorstore/docstore/files（Step1 冒烟残留+此前脏数据导致 reindex 时 Chroma 段错误 0xC0000005；干净库上全新索引无此问题）\n"
        f"- 索引与探针进程均需 PYTHONUTF8=1（kotaemon HtmlReader 用系统默认编码读文件，否则中文 html 报 gbk 解码错）",
        1,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"hit={hit_n}/10; jsonl and report updated")


if __name__ == "__main__":
    main()
