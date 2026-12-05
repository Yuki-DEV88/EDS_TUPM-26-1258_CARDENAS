"""Download the original dataset into data/ (the CSV is not bundled because its license is unknown)."""
import urllib.error
import urllib.request

from analysis import config as cfg

REQUIRED = list(cfg.COLUMN_MAP)


def main():
    cfg.DATA_DIR.mkdir(exist_ok=True)
    req = urllib.request.Request(cfg.FILE_URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SystemExit(f"Download failed: {exc}\nOpen {cfg.DATASET_URL} in a browser, download "
                         f"LLM-inference-benchmark-3.csv and put it in the data/ folder.")
    header = content.split(b"\n", 1)[0].decode("utf-8-sig").strip().split(",")
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise SystemExit(f"Downloaded file is missing expected columns {missing}. Header: {header}")
    cfg.DATA_FILE.write_bytes(content)
    lines = content.count(b"\n")
    print(f"Saved {cfg.DATA_FILE} ({len(content):,} bytes, about {lines} lines)")


if __name__ == "__main__":
    main()
