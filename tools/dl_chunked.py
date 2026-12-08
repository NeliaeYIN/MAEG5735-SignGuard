"""Robust chunked parallel downloader with per-chunk retry and verification.

Usage: python tools/dl_chunked.py <url> <outfile> [nthreads]
"""
import os
import queue
import sys
import threading
import time
import urllib.request

CHUNK = 1024 * 1024


def head_size(url, retries=5):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers["Content-Length"])
        except Exception as exc:  # noqa: BLE001
            print(f"HEAD retry {i + 1}: {exc}", flush=True)
            time.sleep(2 + 2 * i)
    raise RuntimeError("cannot get size")


def fetch_range(url, start, end, retries=6):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            print(f"  short read {start}-{end}: {len(data)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  chunk retry {attempt + 1} @{start}: {exc}", flush=True)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chunk {start}-{end} failed")


def main():
    url, out = sys.argv[1], sys.argv[2]
    nthreads = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    size = head_size(url)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        f.truncate(size)
    jobs = queue.Queue()
    for s in range(0, size, CHUNK):
        jobs.put((s, min(size - 1, s + CHUNK - 1)))
    total_jobs = jobs.qsize()
    done = [0]
    lock = threading.Lock()
    errors = []
    fh = open(out, "r+b", buffering=0)

    def worker():
        while True:
            try:
                s, e = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                data = fetch_range(url, s, e)
                with lock:
                    fh.seek(s)
                    fh.write(data)
                    done[0] += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
            finally:
                jobs.task_done()

    t0 = time.time()
    threads = [threading.Thread(target=worker) for _ in range(nthreads)]
    for t in threads:
        t.start()
    last = -1
    while any(t.is_alive() for t in threads):
        time.sleep(5)
        if done[0] != last:
            last = done[0]
            el = time.time() - t0
            print(f"  {done[0]}/{total_jobs} chunks  {done[0] * CHUNK / 1e6 / max(el, 1e-9):.1f}MB/s",
                  flush=True)
    for t in threads:
        t.join()
    actual = os.path.getsize(out)
    print(f"size {actual}/{size} errors={len(errors)}", flush=True)
    if errors or actual != size:
        print("INCOMPLETE\n" + "\n".join(errors[:5]), flush=True)
        sys.exit(1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
