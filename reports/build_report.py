"""Render the results page.

Jinja2 builds the HTML from ``reports/templates/index.html.j2``; the charts
are Chart.js canvases fed by a JSON block in the page. Run by the Pages
workflow, or by hand:

    python reports/build_report.py --out reports/_site
"""

from __future__ import annotations

import argparse
import datetime
import shutil
from pathlib import Path

from report.data import TEMPLATES, load
from report.render import build_context, render_compare, render_details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/_site", help="output directory")
    args = parser.parse_args()

    context = build_context(load("baseline.json"), load("grf.json"))
    build_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
    context["build_id"] = build_id
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.html").write_text(render_compare(context), encoding="utf-8")
    (out / "details.html").write_text(render_details(context), encoding="utf-8")
    (out / "version.txt").write_text(build_id + chr(10), encoding="utf-8")
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8">'
        '<meta http-equiv="refresh" content="0; url=compare.html">'
        '<title>Bio Linking</title><a href="compare.html">compare.html</a>',
        encoding="utf-8",
    )
    for asset in ("style.css", "app.js"):
        shutil.copyfile(TEMPLATES / asset, out / asset)
    print(f"wrote {out / 'index.html'} and {len(context['panels'])} detail pages")


if __name__ == "__main__":
    main()
