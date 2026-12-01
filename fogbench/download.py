"""Downloads that survive a stalling server: timeouts, retries, and no half-written files."""
import concurrent.futures
import http.client
import shutil
import time
import urllib.request


def fetch(url, target, tries=8):
    """Download to a .part file and rename, so a stalled or killed transfer never leaves a broken file."""
    part = target.with_name(target.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=15) as response, open(part, "wb") as f:
                shutil.copyfileobj(response, f)
            part.replace(target)
            return
        except (OSError, http.client.HTTPException):
            if attempt == tries:
                raise
            time.sleep(attempt)


def fetch_missing(jobs, workers=8):
    """Fetch every (url, target) whose target does not exist yet, several at a time."""
    missing = [(url, target) for url, target in jobs if not target.exists()]
    print(f"{len(jobs) - len(missing)} files already present, fetching {len(missing)}")
    # Image servers stall single connections for long stretches; parallel fetches ride through it.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, url, target) for url, target in missing]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if i % 50 == 0 or i == len(missing):
                print(f"  {i}/{len(missing)} files", flush=True)
