#!/usr/bin/env python3

import argparse
import csv
import os
import sys
from pathlib import Path

import requests


COLLECTION_ID = 3917698
API_BASE = "https://api.figshare.com/v2"


def get_json(session, url, **kwargs):
    r = session.get(url, timeout=60, **kwargs)
    r.raise_for_status()
    return r.json()


def get_collection_articles(session):
    """
    Kaya2018 collection contains multiple paradigms.
    Retrieve all articles and later filter CLA only.
    """
    url = f"{API_BASE}/collections/{COLLECTION_ID}/articles"

    articles = []
    page = 1

    while True:
        items = get_json(
            session,
            url,
            params={
                "page": page,
                "page_size": 100,
            },
        )

        if not items:
            break

        articles.extend(items)

        if len(items) < 100:
            break

        page += 1

    return articles


def get_article_files(session, article_id):
    url = f"{API_BASE}/articles/{article_id}/files"
    return get_json(session, url)


def is_cla(title):
    """
    CLA = classical left/right hand motor imagery paradigm.
    Keep matching slightly loose because Figshare titles may vary.
    """
    return "CLA" in title.upper()


def subject_matches(title, subject):
    if subject is None:
        return True

    subject = subject.upper()

    candidates = [
        f"SUBJECT{subject}",
        f"SUBJECT-{subject}",
        f"SUBJECT_{subject}",
    ]

    title_upper = title.upper().replace(" ", "")

    return any(x in title_upper for x in candidates)


def human_size(n):
    n = int(n or 0)

    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024

    return f"{n:.2f} PB"


def build_manifest(session, subject=None):
    articles = get_collection_articles(session)

    print(f"[INFO] Collection articles: {len(articles)}")

    cla_articles = [
        a for a in articles
        if is_cla(a.get("title", ""))
        and subject_matches(a.get("title", ""), subject)
    ]

    print(f"[INFO] Matching CLA articles: {len(cla_articles)}")

    rows = []

    for article in cla_articles:
        article_id = article["id"]
        title = article.get("title", "")

        files = get_article_files(session, article_id)

        for f in files:
            rows.append(
                {
                    "article_id": article_id,
                    "article_title": title,
                    "file_id": f.get("id"),
                    "file_name": f.get("name"),
                    "size": f.get("size", 0),
                    "md5": f.get("computed_md5", ""),
                    "download_url": f.get("download_url", ""),
                }
            )

    return rows


def save_manifest(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "article_id",
        "article_title",
        "file_id",
        "file_name",
        "size",
        "md5",
        "download_url",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_manifest(rows):
    if not rows:
        print("[WARN] No matching files found.")
        return

    total = 0

    for i, row in enumerate(rows, 1):
        size = int(row["size"] or 0)
        total += size

        print("=" * 80)
        print(f"[{i}] {row['article_title']}")
        print(f"    file : {row['file_name']}")
        print(f"    size : {human_size(size)}")
        print(f"    id   : {row['file_id']}")
        print(f"    url  : {row['download_url']}")

    print("=" * 80)
    print(f"[INFO] Files: {len(rows)}")
    print(f"[INFO] Total size: {human_size(total)}")


def download_file(session, row, output_dir):
    url = row["download_url"]
    filename = row["file_name"]

    if not url:
        raise RuntimeError(f"No download URL for {filename}")

    output_dir.mkdir(parents=True, exist_ok=True)

    target = output_dir / filename
    tmp = target.with_suffix(target.suffix + ".part")

    if target.exists():
        expected = int(row["size"] or 0)

        if expected and target.stat().st_size == expected:
            print(f"[SKIP] {target}")
            return

    print(f"[DOWN] {filename}")
    print(f"       {url}")

    with session.get(url, stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()

        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    f.write(chunk)

    tmp.rename(target)

    expected = int(row["size"] or 0)

    if expected and target.stat().st_size != expected:
        raise RuntimeError(
            f"Size mismatch: {filename}: "
            f"{target.stat().st_size} != {expected}"
        )

    print(f"[OK]   {target}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="./raw",
        help="Download directory",
    )

    parser.add_argument(
        "--manifest",
        default="./kaya2018_cla_manifest.csv",
    )

    parser.add_argument(
        "--subject",
        default=None,
        help="Only show/download subject, e.g. A, B, C",
    )

    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Only retrieve file manifest, do not download",
    )

    parser.add_argument(
        "--download",
        action="store_true",
        help="Download matching CLA files",
    )

    args = parser.parse_args()

    session = requests.Session()

    session.headers.update(
        {
            "User-Agent": "Kaya2018-Downloader/1.0"
        }
    )

    try:
        rows = build_manifest(
            session=session,
            subject=args.subject,
        )
    except Exception as e:
        print(f"[ERROR] Cannot access Figshare API: {e}")
        sys.exit(1)

    print_manifest(rows)

    manifest_path = Path(args.manifest)
    save_manifest(rows, manifest_path)

    print(f"\n[INFO] Manifest saved to: {manifest_path.resolve()}")

    if args.list_only:
        return

    if args.download:
        output_dir = Path(args.output_dir)

        for row in rows:
            download_file(
                session=session,
                row=row,
                output_dir=output_dir,
            )


if __name__ == "__main__":
    main()