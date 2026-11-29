#!/usr/bin/env bash
# Download all datasets (~60 MB of data + ~250 MB of commit-only git histories).
set -euo pipefail
mkdir -p data/raw && cd data/raw

# 1. ApacheJIT (MSR 2022) - 106,674 labelled commits from 15 Apache projects
[ -d apachejit ] || git clone --depth 1 https://github.com/hosseinkshvrz/apachejit.git

# 2. HDFS log-key sessions (DeepLog replication data, parsed from LogHub HDFS_v1)
if [ ! -d hdfs ]; then
  git clone --depth 1 https://github.com/wuyifan18/DeepLog.git /tmp/deeplog_src
  mkdir -p hdfs && cp /tmp/deeplog_src/data/hdfs_* hdfs/ && rm -rf /tmp/deeplog_src
fi
cd ../..

# 3. Commit messages for every ApacheJIT commit (treeless clones: commits only)
python scripts/fetch_commit_messages.py
echo "Data ready in data/raw/"
