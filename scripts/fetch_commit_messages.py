"""Attach commit messages to the ApacheJIT dataset.

ApacheJIT ships commit-level metrics only. This script clones every Apache
project as a *treeless* bare repository (commits only, no file contents, a few
MB each) and extracts the message of each commit referenced by the dataset.

Usage:
    python scripts/fetch_commit_messages.py --apachejit data/raw/apachejit \
        --repos data/raw/repos --out data/raw/commit_messages.parquet
"""
from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

SEP_FIELD, SEP_REC = "\x1f", "\x1e"


def clone(project: str, repos_dir: Path) -> Path:
    name = project.split("/")[1]
    target = repos_dir / f"{name}.git"
    if not target.exists():
        subprocess.run(
            ["git", "clone", "-q", "--bare", "--filter=tree:0",
             f"https://github.com/{project}", str(target)],
            check=True,
        )
    return target


def read_messages(repo: Path) -> dict[str, str]:
    out = subprocess.run(
        ["git", "--git-dir", str(repo), "log", "--all",
         f"--format=%H{SEP_FIELD}%B{SEP_REC}"],
        check=True, capture_output=True, text=True, errors="replace",
    ).stdout
    msgs = {}
    for rec in out.split(SEP_REC):
        rec = rec.strip("\n")
        if SEP_FIELD in rec:
            sha, body = rec.split(SEP_FIELD, 1)
            msgs[sha.strip()] = body.strip()
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apachejit", type=Path, default=Path("data/raw/apachejit"))
    ap.add_argument("--repos", type=Path, default=Path("data/raw/repos"))
    ap.add_argument("--out", type=Path, default=Path("data/raw/commit_messages.parquet"))
    args = ap.parse_args()
    args.repos.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.apachejit / "dataset" / "apachejit_total.csv")
    projects = sorted(df.project.unique())
    # hadoop-hdfs / hadoop-mapreduce were merged into apache/hadoop: search there too.
    with ThreadPoolExecutor(max_workers=6) as pool:
        repos = dict(zip(projects, pool.map(lambda p: clone(p, args.repos), projects)))
    if "apache/hadoop" not in repos:
        repos["apache/hadoop"] = clone("apache/hadoop", args.repos)

    all_msgs: dict[str, str] = {}
    for project, repo in repos.items():
        all_msgs.update(read_messages(repo))
        print(f"{project:28s} messages indexed: {len(all_msgs):,}")

    df["message"] = df.commit_id.map(all_msgs)
    found = df.message.notna().mean()
    print(f"Matched messages for {found:.1%} of {len(df):,} commits")
    df[["commit_id", "message"]].dropna().to_parquet(args.out, index=False)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
