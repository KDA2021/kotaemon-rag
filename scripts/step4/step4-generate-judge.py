# -*- coding: utf-8 -*-
"""Step4b: 15-question generation quality blind evaluation.

LLM budget (hard stop): 36 counted calls = 30 formal (15 generate + 15 judge) + <=6 retries.
Every counted call is logged to judge-call-log.jsonl before/after.
Note (disclosed in report): AnswerWithInlineCitation internally issues one extra
citation-extraction LLM call per generation (kotaemon pipeline behavior, thinking
already disabled by the Step3f patch); counted budget covers the calls this script
issues directly.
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
from ktem.embeddings.manager import embedding_models_manager  # noqa: E402
from custom.hybrid_retriever import HybridRetriever  # noqa: E402
from custom.onnx_reranker import ONNXReranking  # noqa: E402
import openai  # noqa: E402

OUT = REPO_ROOT / "scripts" / "step4"
GOLDEN = OUT / "golden-set.jsonl"
RESULTS = OUT / "judge-results.jsonl"
CALL_LOG = OUT / "judge-call-log.jsonl"
SELECTED = ["q01", "q05", "q12", "q15", "q19", "q21", "q24", "q26", "q28", "q29", "q31", "q33", "q35", "q37", "q39"]
HARD_BUDGET = 36

CALLS = {"total": 0, "retries": 0}


def log(msg):
    print(msg, flush=True)


def count_call(stage, qid, ok, note=""):
    seq = CALLS["total"] + 1
    CALLS["total"] = seq
    with CALL_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "seq": seq, "id": qid, "stage": stage,
            "ts": datetime.now().isoformat(timespec="seconds"),
            "ok": ok, "note": note,
        }, ensure_ascii=False) + "\n")
        f.flush()
    log(f"[CALL] seq={seq} stage={stage} id={qid} ok={ok} total={seq}/{HARD_BUDGET}")
    if seq > HARD_BUDGET:
        raise RuntimeError(f"LLM budget exceeded: {HARD_BUDGET}")


def main():
    golden = {q["id"]: q for q in [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]}

    app = App()
    settings = app.default_settings.flatten()
    settings["reasoning.options.simple.highlight_citation"] = "inline"
    index = app.index_manager.indices[0]
    index._selector_ui = FileSelector(app, index)
    main_ids = []
    for p in sorted((REPO_ROOT / "scripts" / "step3").glob("fmt-*.json")):
        main_ids.extend(json.loads(p.read_text(encoding="utf-8"))["file_ids"])

    emb = embedding_models_manager[embedding_models_manager.get_default_name()]
    rr = ONNXReranking(model_dir=str(REPO_ROOT / "ktem_app_data" / "models" / "bge-reranker-base"), model_file="model_int8.onnx")
    retriever = HybridRetriever(
        embedding=emb, top_k=10, retrieval_mode="vector", llm_scorer=None, rerankers=[rr],
        get_extra_table=False, mmr=False,
    )
    retriever.Source = index._resources["Source"]
    retriever.Index = index._resources["Index"]
    retriever.VS = index._vs
    retriever.DS = index._docstore
    retriever.FSPath = index._fs_path
    retriever.user_id = "default"
    # reasoning pipeline calls retriever without doc_ids; inject defaults (same as get_pipeline)
    retriever.set_run({".doc_ids": main_ids}, temp=False)

    # judge client (direct DeepSeek, thinking disabled)
    spec = flowsettings.KH_LLMS["openai"]["spec"]
    client = openai.OpenAI(
        base_url=spec.get("base_url") or "https://api.deepseek.com/v1",
        api_key=spec.get("api_key") or "none",
        timeout=300.0,
    )

    def judge(question, ref, answer, evidence):
        prompt = (
            "你是评估裁判。只依据【问题】【参考回答】【待评回答】【证据片段】打分，"
            "不要泄露任何管线信息，不要主观发挥。\n"
            "维度1 faithfulness（1-5）：待评回答是否被证据支持、有无幻觉或与证据矛盾。\n"
            "维度2 correctness（1-5）：待评回答与参考回答的事实一致性（数字/对象/结论是否一致）。\n"
            "必须只输出严格 JSON，无其他文字：{\"faithfulness\":N,\"correctness\":N,\"reasons\":\"一句话\"}\n\n"
            f"【问题】{question}\n【参考回答】{ref}\n【待评回答】{answer[:4000]}\n【证据片段】{evidence[:3000]}"
        )
        for attempt in (1, 2):
            try:
                resp = client.chat.completions.create(
                    model=spec.get("model", "deepseek-v4-flash"),
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=300,
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as e:  # noqa: BLE001
                count_call("judge" if attempt == 1 else "judge-retry", None, ok=False, note=f"{type(e).__name__}: {str(e)[:60]}")
                if attempt == 1:
                    CALLS["retries"] += 1
                    continue
                return -1, -1, f"judge failed: {str(e)[:100]}", 2
            count_call("judge" if attempt == 1 else "judge-retry", None, ok=True, note=f"attempt{attempt}")
            text = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", text, re.S)
            parsed = json.loads(m.group(0)) if m else {}
            f_score = int(parsed.get("faithfulness", -1))
            c_score = int(parsed.get("correctness", -1))
            if 1 <= f_score <= 5 and 1 <= c_score <= 5:
                return f_score, c_score, str(parsed.get("reasons", ""))[:200], attempt
            if attempt == 1:
                CALLS["retries"] += 1
                continue
            return -1, -1, f"judge json parse failed: {text[:80]}", 2

    if RESULTS.exists():
        RESULTS.unlink()

    rows = []
    for qid in SELECTED:
        q = golden[qid]
        state = {"app": {}, "pipeline": {}}
        qa = reasonings["simple"].get_pipeline(settings, state, [retriever])
        chat_text, info_text = "", ""
        t0 = time.perf_counter()
        try:
            stream = qa.stream(q["query"], conv_id=f"step4b-{qid}", history=[])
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
        gen_sec = round(time.perf_counter() - t0, 2)
        count_call("generate", qid, ok=True, note=f"answer_len={len(chat_text)}")
        marks = re.findall(r"[\[【]\d+[\]】]", chat_text)

        t0 = time.perf_counter()
        f_score, c_score, reasons, attempts = judge(q["query"], q["reference_answer"], chat_text, info_text)
        judge_sec = round(time.perf_counter() - t0, 2)
        if f_score < 0:
            # parse failure consumed budget; record and continue
            pass
        row = {
            "id": qid, "query": q["query"],
            "reference_answer": q["reference_answer"],
            "answer": chat_text.strip(),
            "inline_marks": len(marks),
            "judge_json": {"faithfulness": f_score, "correctness": c_score, "reasons": reasons},
            "faithfulness": f_score,
            "correctness": c_score,
            "gen_sec": gen_sec,
            "judge_sec": judge_sec,
        }
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        rows.append(row)
        log(f"[Q] {qid} marks={len(marks)} f={f_score} c={c_score} gen={gen_sec}s judge={judge_sec}s")

    mean_f = round(sum(r["faithfulness"] for r in rows if r["faithfulness"] > 0) / max(1, sum(1 for r in rows if r["faithfulness"] > 0)), 2)
    mean_c = round(sum(r["correctness"] for r in rows if r["correctness"] > 0) / max(1, sum(1 for r in rows if r["correctness"] > 0)), 2)
    log(f"[DONE] calls={CALLS['total']} retries={CALLS['retries']} mean_f={mean_f} mean_c={mean_c}")


if __name__ == "__main__":
    main()
