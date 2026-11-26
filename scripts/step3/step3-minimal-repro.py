# -*- coding: utf-8 -*-
"""Step3e minimal repro: DeepSeek thinking on/off for a LightRAG-style extraction prompt."""
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from theflow.settings import settings as flowsettings  # noqa: E402

import openai  # noqa: E402

PROMPT = (
    "---Goal---\nGiven a text document, identify entities and their relationships.\n"
    "---Steps---\n1. Identify all entities (person, organization, event, concept).\n"
    "2. Output JSON with keys 'entities' and 'relationships'.\n"
    "---Text---\n"
    "云帆科技是一家总部位于杭州的跨境电商SaaS公司，成立于2018年，员工600人。"
    "其明星产品是订单管理平台云帆ERP。2026年该公司招聘后端开发工程师，月薪22-35K。\n"
    "---Output---\n"
)


async def ask(client, extra, label):
    resp = await client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=1500,
        temperature=0.2,
        **extra,
    )
    content = resp.choices[0].message.content
    has_json = bool(content) and ("entities" in content or "云帆" in content)
    print(f"[{label}] content_len={len(content or '')} has_entities_key={'entities' in (content or '')} "
          f"sample={repr((content or '')[:120])}")
    return content


async def main():
    spec = flowsettings.KH_LLMS["openai"]["spec"]
    client = openai.AsyncOpenAI(
        base_url=spec.get("base_url") or "https://api.deepseek.com/v1",
        api_key=spec.get("api_key") or "none",
        timeout=300.0,
    )
    c1 = await ask(client, {}, "thinking-ON ")
    c2 = await ask(client, {"extra_body": {"thinking": {"type": "disabled"}}}, "thinking-OFF")
    print("RESULT:", json.dumps({"thinking_on_len": len(c1 or ""), "thinking_off_len": len(c2 or "")}))


asyncio.run(main())
