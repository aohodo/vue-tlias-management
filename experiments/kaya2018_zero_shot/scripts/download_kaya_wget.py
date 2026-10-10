import json
import os
import subprocess

manifest = "experiments/kaya2018_zero_shot/raw/manifest.json"
out_dir = "experiments/kaya2018_zero_shot/raw"

with open(manifest, "r") as f:
    items = json.load(f)

targets = []

for x in items:
    p = x["path"]

    # 只下载 session-0
    if "/ses-0/" not in p:
        continue

    # 需要的文件
    if not (
        p.endswith(".bdf")
        or p.endswith("_events.tsv")
        or p.endswith("_eeg.json")
        or p.endswith("_channels.tsv")
    ):
        continue

    targets.append(x)


print("files:", len(targets))

for x in targets:
    filename = os.path.basename(x["path"])
    dst = os.path.join(out_dir, filename)

    if os.path.exists(dst):
        print("exists:", filename)
        continue

    print("download:", filename)

    cmd = [
        "wget",
        "-4",
        "-c",
        "--timeout=30",
        "--tries=3",
        "-O",
        dst,
        x["bytes_url"],
    ]

    subprocess.run(cmd, check=True)

print("DONE")