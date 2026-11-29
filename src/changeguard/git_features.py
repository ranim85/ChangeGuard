"""Extract the 14 JIT change metrics (Kamei et al., TSE 2013) from a local git repository.

This makes the trained model usable on *any* repository - e.g. in a CI job that
scores every pull request. Definitions follow the ApacheJIT paper:

    la/ld   lines added / deleted          nf   files modified
    nd      directories modified           ns   subsystems (top-level dirs) modified
    ent     entropy of changes across files
    ndev    developers that previously changed the files
    age     mean days since the files' last change
    nuc     unique previous changes to the files
    aexp    author's previous commits      arexp  recency-weighted author experience
    asexp   author's previous commits in the same subsystems
    fix     commit message looks like a bug fix
"""
from __future__ import annotations

import math
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

FIX_RE = re.compile(r"\b(fix(e[sd])?|bug|defect|patch|issue|error|crash|fault)\b", re.I)
MAX_FILES_FOR_HISTORY = 50


def _git(repo: str | Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, errors="replace").stdout


@dataclass
class ChangeFeatures:
    sha: str
    message: str
    author_date: int
    la: float = 0
    ld: float = 0
    nf: float = 0
    nd: float = 0
    ns: float = 0
    ent: float = 0
    ndev: float = 0
    age: float = 0
    nuc: float = 0
    aexp: float = 0
    arexp: float = 0
    asexp: float = 0
    fix: float = 0

    def metrics(self) -> dict[str, float]:
        d = asdict(self)
        for k in ("sha", "message", "author_date"):
            d.pop(k)
        return d


def extract(repo: str | Path, rev: str = "HEAD") -> ChangeFeatures:
    sha, author, ts, *msg = _git(repo, "show", "-s", "--format=%H%n%ae%n%at%n%B", rev).split("\n")
    message, ts = "\n".join(msg).strip(), int(ts)
    numstat = _git(repo, "show", "--numstat", "--format=", rev).strip().splitlines()
    files: dict[str, int] = {}
    la = ld = 0
    for line in numstat:
        a, d, path = line.split("\t", 2)
        a, d = (int(a) if a != "-" else 0), (int(d) if d != "-" else 0)   # "-" = binary file
        la, ld = la + a, ld + d
        files[path] = a + d
    total = sum(files.values())
    ent = -sum((c / total) * math.log2(c / total) for c in files.values() if c) if total else 0.0
    dirs = {str(Path(p).parent) for p in files}
    subsystems = {p.split("/")[0] if "/" in p else "." for p in files}

    # history of the touched files strictly before this commit
    devs, ages, prior_changes = set(), [], set()
    for path in list(files)[:MAX_FILES_FOR_HISTORY]:
        out = _git(repo, "log", "--format=%H %ae %at", f"{sha}~1", "--", path) \
            if _has_parent(repo, sha) else ""
        rows = [r.split() for r in out.strip().splitlines() if r]
        for h, email, _ in rows:
            devs.add(email)
            prior_changes.add(h)
        if rows:
            ages.append((ts - int(rows[0][2])) / 86400)

    author_log = _git(repo, "log", "--format=%at", f"--author={author}", f"{sha}~1") \
        if _has_parent(repo, sha) else ""
    author_ts = [int(t) for t in author_log.split()]
    arexp = sum(1.0 / (1 + (ts - t) / (365 * 86400)) for t in author_ts)
    asexp = 0
    if author_ts and _has_parent(repo, sha):
        sub_args = [s for s in subsystems if s != "."]
        if sub_args:
            asexp = len(_git(repo, "log", "--format=%H", f"--author={author}", f"{sha}~1",
                             "--", *sub_args).split())
    return ChangeFeatures(
        sha=sha, message=message, author_date=ts, la=la, ld=ld, nf=len(files), nd=len(dirs),
        ns=len(subsystems), ent=ent, ndev=len(devs), age=(sum(ages) / len(ages)) if ages else 0,
        nuc=len(prior_changes), aexp=len(author_ts), arexp=arexp, asexp=asexp,
        fix=float(bool(FIX_RE.search(message))),
    )


def _has_parent(repo: str | Path, sha: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", f"{sha}~1"],
                          capture_output=True).returncode == 0


def extract_with_history(repo: str | Path, rev: str = "HEAD", k: int = 8):
    """Features of `rev` plus its k first-parent predecessors (oldest first)."""
    shas = _git(repo, "rev-list", "--first-parent", f"--max-count={k + 1}", rev).split()
    target = extract(repo, shas[0])
    history = [extract(repo, s) for s in reversed(shas[1:])]
    return target, history
