import json
from pathlib import Path
import requests

MANIFEST = Path("manifest.json")
OUT_ROOT = Path("Kaya2018_BIDS")

# sub-1 + 后续审计需要的根目录元数据
KEEP_PREFIXES = (
    "sub-1/",
)

KEEP_FILES = {
    "README.md",
    "dataset_description.json",
    "participants.tsv",
    "participants.json",
    "code/Kaya2018.metadata.yaml",
}

with MANIFEST.open("r", encoding="utf-8") as f:
    manifest = json.load(f)

selected = []

for item in manifest:
    path = item.get("path", "")

    if path in KEEP_FILES or path.startswith(KEEP_PREFIXES):
        selected.append(item)

print(f"Selected {len(selected)} files")

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0"})

for i, item in enumerate(selected, 1):
    rel_path = item["path"]

    # 兼容 NEMAR manifest 可能使用的不同 URL 字段
    url = (
        item.get("bytes_url")
        or item.get("download_url")
        or item.get("url")
    )

    if not url:
        print(f"[NO URL] {rel_path}")
        print("Available keys:", list(item.keys()))
        continue

    dst = OUT_ROOT / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists() and dst.stat().st_size > 0:
        print(f"[{i}/{len(selected)}] SKIP {rel_path}")
        continue

    print(f"[{i}/{len(selected)}] DOWN {rel_path}")

    tmp = dst.with_suffix(dst.suffix + ".part")

    with session.get(url, stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()

        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)

    tmp.rename(dst)

    print(f"    -> {dst.stat().st_size / 1024 / 1024:.2f} MB")

print("DONE")
