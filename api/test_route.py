# -*- coding: utf-8 -*-
"""Route classifier validation (zero LLM): prints routing for 10 questions."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from api.main import classify  # noqa: E402

CASES = [
    ("g1", "2026 年最新简历规范与旧版简历规范的主要区别有哪些？", "graph"),
    ("g2", "六大行业中，研发技术岗位薪酬最高的是哪个行业？", "graph"),
    ("g3", "2026 届秋招产品经理岗位的面试流程包含哪些环节？", "graph"),
    ("g4", "语料中哪些虚构公司正在招聘数据分析师？", "graph"),
    ("g5", "星图科技在不同文档中出现的岗位与薪资信息，新旧版本有什么差异？", "graph"),
    ("q01", "云帆科技后端开发工程师岗位的薪资范围是多少？", "hybrid"),
    ("q31", "简历上需要填写年龄和婚姻状况吗？", "hybrid"),
    ("f1", "白泽生物实验员岗位的月薪范围是多少？", "hybrid"),
    ("f2", "面试后的感谢信建议在什么时间发送？", "hybrid"),
    ("f3", "磐石物流仓储主管需要管理多大规模的拣选团队？", "hybrid"),
]

ok = True
for cid, query, expect in CASES:
    got = classify(query)
    mark = "OK " if got == expect else "MISS"
    if got != expect:
        ok = False
    print(f"[{mark}] {cid}: {got} (expect {expect}) | {query[:30]}")

print("ALL PASS" if ok else "HAS MISSES")
