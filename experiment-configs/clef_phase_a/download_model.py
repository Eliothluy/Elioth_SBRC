"""Download Cloudflare/clef-flash to the default HF cache (task B)."""
import os, sys, time

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
from huggingface_hub import snapshot_download

ATTEMPTS = 2
for attempt in range(1, ATTEMPTS + 1):
    try:
        t0 = time.time()
        path = snapshot_download("Cloudflare/clef-flash")
        print(f"OK attempt {attempt}: {path} in {time.time()-t0:.0f}s", flush=True)
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        print(f"attempt {attempt} FAILED: {type(exc).__name__}: {exc}", flush=True)
        if attempt < ATTEMPTS:
            time.sleep(20)
print("DOWNLOAD_FAILED", flush=True)
sys.exit(1)
