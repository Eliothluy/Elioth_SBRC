"""Resume the official Cloudflare/clef-flash snapshot download (Phase A).

Detached runner: survives client crashes (campaign rule). Two attempts,
resumes partial .incomplete blobs automatically via the xet/hub cache.
"""
import os
import sys
import time
import traceback

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")  # deprecated but harmless
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import snapshot_download

REPO = "Cloudflare/clef-flash"
ATTEMPTS = 2

def main() -> int:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            print(f"[attempt {attempt}] snapshot_download({REPO})", flush=True)
            path = snapshot_download(REPO)
            print(f"DONE {path}", flush=True)
            return 0
        except Exception:
            traceback.print_exc()
            if attempt < ATTEMPTS:
                print("retrying in 20 s ...", flush=True)
                time.sleep(20)
    print("FAILED after all attempts", flush=True)
    return 1

if __name__ == "__main__":
    sys.exit(main())
