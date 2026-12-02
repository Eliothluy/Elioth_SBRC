#!/usr/bin/env python
"""Run the 20 /v1/systemone requests (10 states x nosla/sla) sequentially.

Records wall latency per request, samples the server's RssAnon/VmRSS every
second (peak tracker), and stores the full answers (probabilities over the 128
options). Also reads server-side timing from the response usage field.
"""
import glob
import json
import threading
import time
import urllib.request

SERVER = "http://127.0.0.1:8901/v1/systemone"
SRV_PID = int([l.split(":")[1] for l in open("/proc/self/status") and [0]][0]) if False else None
OUT = "/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/results.json"


class MemWatcher(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.running = True
        self.peak_anon = 0
        self.peak_rss = 0

    def run(self):
        while self.running:
            try:
                with open(f"/proc/{self.pid}/status") as f:
                    for line in f:
                        if line.startswith("RssAnon:"):
                            self.peak_anon = max(self.peak_anon, int(line.split()[1]))
                        elif line.startswith("VmRSS:"):
                            self.peak_rss = max(self.peak_rss, int(line.split()[1]) // 1024)
            except OSError:
                break
            time.sleep(1.0)


def find_server_pid():
    import subprocess
    out = subprocess.run(["ps", "-eo", "pid,comm"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == "llama-server":
            return int(parts[0])
    raise RuntimeError("llama-server not found")


def post(body: bytes, timeout=900):
    req = urllib.request.Request(
        SERVER, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read())
    return time.perf_counter() - t0, payload


def main():
    pid = find_server_pid()
    files = sorted(glob.glob("/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/requests/*.json"))
    print(f"server pid {pid}, {len(files)} requests", flush=True)
    results = []
    for i, path in enumerate(files):
        name = path.split("/")[-1].replace(".json", "")
        body = open(path, "rb").read()
        watcher = MemWatcher(pid)
        watcher.start()
        t0 = time.perf_counter()
        try:
            dt, payload = post(body)
            err = None
        except Exception as e:  # noqa
            dt = time.perf_counter() - t0
            payload, err = None, f"{type(e).__name__}: {e}"
        watcher.running = False
        watcher.join(2.0)
        rec = {
            "request": name,
            "wall_s": round(dt, 2),
            "peak_anon_mb": round(watcher.peak_anon / 1024, 1),
            "peak_rss_mb": watcher.peak_rss,
            "error": err,
            "answers": (payload or {}).get("answers"),
            "usage": (payload or {}).get("usage"),
        }
        results.append(rec)
        ans = (payload or {}).get("answers") or {}
        action = ans.get("action") or {}
        print(f"[{i+1:2d}/{len(files)}] {name}: {dt:7.2f}s  choice={action.get('choice')} "
              f"conf={action.get('confidence')}  anon_peak={rec['peak_anon_mb']}MB "
              f"{'ERR:' + str(err) if err else ''}", flush=True)
        with open(OUT, "w") as f:
            json.dump(results, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
