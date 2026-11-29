"""Command line interface.

    changeguard score --repo . --rev HEAD              # score one commit
    changeguard score --repo . --range origin/main..HEAD --markdown report.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from changeguard.git_features import extract_with_history
from changeguard.inference import ChangeRiskPredictor

ICON = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟢"}


def _revs(repo: str, rev: str | None, rng: str | None) -> list[str]:
    if rng:
        out = subprocess.run(["git", "-C", repo, "rev-list", "--reverse", "--no-merges", rng],
                             check=True, capture_output=True, text=True).stdout.split()
        return out
    return [rev or "HEAD"]


def score(args: argparse.Namespace) -> int:
    predictor = ChangeRiskPredictor(args.artifacts)
    results = []
    for rev in _revs(args.repo, args.rev, args.range):
        target, history = extract_with_history(args.repo, rev, predictor.k)
        hist = []
        prev_ts = None
        for h in history:
            d = h.metrics()
            d["dt_hours"] = 0.0 if prev_ts is None else max(h.author_date - prev_ts, 0) / 3600
            prev_ts = h.author_date
            hist.append(d)
        rep = predictor.predict(target.message, target.metrics(), hist)
        results.append({"sha": target.sha, "subject": target.message.splitlines()[0][:80]
                        if target.message else "", **rep.to_dict()})

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(f"{ICON[r['level']]} {r['sha'][:8]} {r['level']:6s} p={r['probability']:.2f}  {r['subject']}")
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(to_markdown(results))
    worst = max((r["probability"] for r in results), default=0.0)
    return 1 if args.fail_above is not None and worst >= args.fail_above else 0


def to_markdown(results: list[dict]) -> str:
    lines = ["## 🛡️ ChangeGuard risk review", "",
             "| Commit | Risk | P(bug-inducing) | Size (+/-) | Files | Attention on |",
             "|---|---|---|---|---|---|"]
    for r in results:
        m = r["metrics"]
        toks = ", ".join(f"`{t['token']}`" for t in r["top_tokens"][:3]) or "-"
        lines.append(f"| `{r['sha'][:8]}` {r['subject']} | {ICON[r['level']]} **{r['level']}** | "
                     f"{r['probability']:.2f} | +{int(m['la'])} / -{int(m['ld'])} | {int(m['nf'])} | {toks} |")
    high = [r for r in results if r["level"] != "LOW"]
    lines += ["", f"**{len(high)}/{len(results)}** change(s) flagged for careful review."
              if high else "No risky change detected. ✅", "",
              "<sub>Model: BiGRU + attention over commit message, GRU over project history, "
              "change metrics. Trained on ApacheJIT (2003-2016).</sub>"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="changeguard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score commits of a local git repository")
    s.add_argument("--repo", default=".")
    s.add_argument("--rev")
    s.add_argument("--range", help="git revision range, e.g. origin/main..HEAD")
    s.add_argument("--artifacts", default="artifacts/jit")
    s.add_argument("--json", action="store_true")
    s.add_argument("--markdown", help="write a Markdown report (used as PR comment)")
    s.add_argument("--fail-above", type=float, help="exit 1 if any risk >= this value")
    args = ap.parse_args(argv)
    sys.exit(score(args))


if __name__ == "__main__":
    main()
