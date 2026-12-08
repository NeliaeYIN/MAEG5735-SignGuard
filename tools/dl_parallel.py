"""Parallel segmented HTTP downloader (multi-thread, resumable).

Usage: python tools/dl_parallel.py <url> <outfile> [nthreads]
"""
import os
import sys
import threading
import time
import urllib.request

CHUNK = 1024 * 512


def get_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"]), r.headers.get("Accept-Ranges", "")


def worker(url, path, start, end, progress, lock, retries=5):
    pos = start
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                with open(path, "r+b") as f:
                    f.seek(pos)
                    while pos <= end:
                        block = r.read(min(CHUNK, end - pos + 1))
                        if not block:
                            break
                        f.write(block)
                        pos += len(block)
                        with lock:
                            progress[0] += len(block)
            if pos > end:
                return
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {attempt + 1} at {pos}: {exc}", flush=True)
            time.sleep(2 + attempt)
    raise RuntimeError(f"failed segment {start}-{end}")


def main():
    url, out = sys.argv[1], sys.argv[2]
    nthreads = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    size, ranges = get_size(url)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if not os.path.exists(out) or os.path.getsize(out) != size:
        with open(out, "wb") as f:
            f.truncate(size)
    print(f"size={size / 1e6:.1f}MB ranges={ranges} threads={nthreads}", flush=True)
    step = size // nthreads + 1
    progress = [0]
    lock = threading.Lock()
    threads = []
    t0 = time.time()
    for i in range(nthreads):
        s = i * step
        e = min(size - 1, s + step - 1)
        if s > e:
            break
        t = threading.Thread(target=worker, args=(url, out, s, e, progress, lock))
        t.start()
        threads.append(t)
    for t in threads:
        while t.is_alive():
            t.join(timeout=5)
            el = time.time() - t0
            print(f"  {progress[0] / 1e6:.1f}/{size / 1e6:.1f}MB  "
                  f"{progress[0] / 1024 / max(el, 1e-9):.0f}KB/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
