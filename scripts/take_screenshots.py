"""Capture documentation screenshots of the running demo (port 7860) and API (port 8000).

    make api & make demo &
    python scripts/take_screenshots.py [--chrome /usr/bin/google-chrome]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("docs/images")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", help="path to a Chrome/Chromium binary (optional)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome) if args.chrome else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=1.5)

        # 1. change risk tab with a risky example
        page.goto("http://localhost:7860", wait_until="networkidle")
        page.get_by_label("Commit message").fill(
            "HBASE-21234 Rewrite region split procedure and add async retry on failover")
        for label, value in [("Lines added", "950"), ("Lines deleted", "310"), ("Files", "24"),
                             ("Directories", "9"), ("Subsystems", "3"),
                             ("Prior developers on files", "6"), ("Days since files last changed", "4"),
                             ("Author experience (commits)", "25")]:
            page.get_by_label(label, exact=True).fill(value)
        page.get_by_role("button", name="Assess risk").click()
        page.get_by_text("risk", exact=False).last.wait_for()
        page.wait_for_timeout(2500)
        page.screenshot(path=OUT / "demo_change_risk.png", full_page=True)

        # 2. log anomaly tab with an aborted session
        page.get_by_role("tab", name="Log anomaly detection").click()
        box = page.get_by_label("Log event keys (HDFS templates 1-28)")
        box.fill("5 22 5 5 7 11 9 11 9 11 9 26 26 26 2 3")
        page.get_by_role("button", name="Analyse session").click()
        page.wait_for_timeout(3000)
        page.screenshot(path=OUT / "demo_log_anomaly.png", full_page=True)

        # 3. OpenAPI docs
        page.goto("http://localhost:8000/docs", wait_until="networkidle")
        page.wait_for_timeout(1500)
        page.screenshot(path=OUT / "api_swagger.png")
        browser.close()
    print("Screenshots written to", OUT)


if __name__ == "__main__":
    main()
