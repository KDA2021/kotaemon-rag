# -*- coding: utf-8 -*-
"""Download fasttext lid.176.bin from ModelScope into FTLANG_CACHE (streaming, resume)."""
import os
import sys
import time
from pathlib import Path

import requests

CACHE = Path(os.environ["FTLANG_CACHE"])
URL = "https://modelscope.cn/api/v1/models/facebook/fasttext-language-identification/repo?Revision=master&FilePath=lid.176.bin"
DEST = CACHE / "lid.176.bin"


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    headers = {}
    start = DEST.stat().st_size if DEST.exists() else 0
    if start:
        headers["Range"] = f"bytes={start}-"
    t0 = time.time()
    last_log = t0
    with s.get(URL, stream=True, timeout=(10, 120), headers=headers) as r:
        print(f"status={r.status_code} content-range={r.headers.get('Content-Range')}", flush=True)
        if r.status_code not in (200, 206):
            print(r.text[:300], flush=True)
            sys.exit(1)
        mode = "ab" if r.status_code == 206 else "wb"
        with DEST.open(mode) as f:
            for chunk in r.iter_content(1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                now = time.time()
                if now - last_log > 10:
                    print(f"  {DEST.stat().st_size/1e6:.1f}MB {(DEST.stat().st_size-start)/(now-t0)/1024:.0f}KB/s", flush=True)
                    last_log = now
    print(f"DONE {DEST.stat().st_size} bytes in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
