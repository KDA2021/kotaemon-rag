"""Chunked download of Qdrant/bge-small-zh-v1.5 from ModelScope into fastembed cache."""
import os
import sys
import time
from pathlib import Path

import requests

REPO = "Qdrant/bge-small-zh-v1.5"
BASE = f"https://modelscope.cn/api/v1/models/{REPO}/repo?Revision=master&FilePath="
CACHE = Path(os.environ["FASTEMBED_CACHE_PATH"])
SNAPSHOT_ROOT = CACHE / f"models--{REPO.replace('/', '--')}"
REF_FILE = SNAPSHOT_ROOT / "refs" / "main"
SHA = "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59"
ONNX_SIZE = 94781076
SMALL = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
CHUNK = 2 << 20  # 2 MiB


def get(s, url, **kw):
    last = None
    for i in range(5):
        try:
            return s.get(url, timeout=(10, 90), **kw)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  retry {i+1}: {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(2 * (i + 1))
    raise last


def main():
    s = requests.Session()
    snap = SNAPSHOT_ROOT / "snapshots" / SHA
    snap.mkdir(parents=True, exist_ok=True)
    REF_FILE.parent.mkdir(parents=True, exist_ok=True)
    REF_FILE.write_text(SHA)

    for name in SMALL:
        dest = snap / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"skip {name}", flush=True)
            continue
        r = get(s, BASE + name)
        if r.status_code != 200:
            print(f"FAIL {name} status={r.status_code}", flush=True)
            continue
        dest.write_bytes(r.content)
        print(f"done {name} {dest.stat().st_size}", flush=True)

    dest = snap / "model_optimized.onnx"
    part = snap / "model_optimized.onnx.part"
    if part.exists() and part.stat().st_size > 0:
        part.unlink()  # stale hf-mirror chunks, restart clean from modelscope
    if dest.exists() and dest.stat().st_size == ONNX_SIZE:
        print("skip onnx (complete)", flush=True)
        print("ALL FILES READY", flush=True)
        return

    t0 = time.time()
    with part.open("wb") as f:
        pos = 0
        while pos < ONNX_SIZE:
            end = min(pos + CHUNK, ONNX_SIZE) - 1
            r = get(s, BASE + "model_optimized.onnx",
                    headers={"Range": f"bytes={pos}-{end}"})
            if r.status_code not in (206, 200):
                print(f"FAIL chunk {pos} status={r.status_code}", flush=True)
                raise SystemExit(1)
            data = r.content
            if not data:
                print(f"empty chunk at {pos}", flush=True)
                time.sleep(3)
                continue
            f.write(data)
            pos += len(data)
            if pos % (10 * CHUNK) == 0:
                dt = time.time() - t0
                print(f"  {pos}/{ONNX_SIZE} {pos//(1<<20)}MB {pos/dt/1024:.0f}KB/s", flush=True)
    if part.stat().st_size == ONNX_SIZE:
        part.replace(dest)
        print(f"done onnx {ONNX_SIZE} in {time.time()-t0:.0f}s", flush=True)
        print("ALL FILES READY", flush=True)
    else:
        print(f"INCOMPLETE onnx {part.stat().st_size}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
