# -*- coding: utf-8 -*-
"""Step3c: download bge-reranker-base ONNX (int8, 266MB) + tokenizer from ModelScope.

Target layout: ktem_app_data/models/bge-reranker-base/
  model_int8.onnx  config.json  tokenizer.json  tokenizer_config.json
"""
import os
import sys
import time
from pathlib import Path

import requests

DEST = Path(__file__).resolve().parents[2] / "ktem_app_data" / "models" / "bge-reranker-base"
BASE = "https://modelscope.cn/api/v1/models/Xenova/bge-reranker-base/repo?Revision=master&FilePath="
FILES = {
    "onnx/model_int8.onnx": "model_int8.onnx",
    "config.json": "config.json",
    "tokenizer.json": "tokenizer.json",
    "tokenizer_config.json": "tokenizer_config.json",
    "special_tokens_map.json": "special_tokens_map.json",
}
CHUNK = 4 << 20


def get(s, url, **kw):
    last = None
    for i in range(6):
        try:
            return s.get(url, timeout=(10, 180), **kw)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  retry {i+1}: {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(2 * (i + 1))
    raise last


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    for remote, local in FILES.items():
        out = DEST / local
        if out.exists() and out.stat().st_size > 1000 and local != "model_int8.onnx":
            print(f"skip {local}", flush=True)
            continue
        r = get(s, BASE + remote)
        if r.status_code != 200:
            print(f"FAIL {remote} status={r.status_code}", flush=True)
            sys.exit(1)
        if len(r.content) > 2 << 20 and False:  # small files below
            pass
        out.write_bytes(r.content)
        print(f"done {local} {out.stat().st_size}", flush=True)

    # big file: chunked with resume
    out = DEST / "model_int8.onnx"
    total = 278825308
    if out.exists() and out.stat().st_size == total:
        print("skip model_int8.onnx (complete)", flush=True)
        print("ALL READY", flush=True)
        return
    t0 = time.time()
    start = out.stat().st_size if out.exists() else 0
    with out.open("ab") as f:
        pos = start
        while pos < total:
            end = min(pos + CHUNK, total) - 1
            r = get(s, BASE + "onnx/model_int8.onnx", headers={"Range": f"bytes={pos}-{end}"})
            if r.status_code not in (206, 200):
                print(f"FAIL chunk {pos} status={r.status_code}", flush=True)
                sys.exit(1)
            data = r.content
            if not data:
                print(f"empty chunk at {pos}", flush=True)
                time.sleep(3)
                continue
            f.write(data)
            pos += len(data)
            if pos % (8 * CHUNK) == 0:
                dt = time.time() - t0
                print(f"  {pos}/{total} {pos/dt/1024:.0f}KB/s", flush=True)
    print(f"DONE {out.stat().st_size} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
