"""Render the results page.

Jinja2 builds the HTML from ``reports/templates/index.html.j2``; the charts
are Chart.js canvases fed by a JSON block in the page. Run by the Pages
workflow, or by hand:

    python reports/build_report.py --out reports/_site
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from report.data import TEMPLATES, load
from report.render import build_context, detail_filename, render_detail, render_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/_site", help="output directory")
    args = parser.parse_args()

    context = build_context(load("baseline.json"), load("grf.json"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(render_index(context), encoding="utf-8")
    for panel in context["panels"]:
        (out / detail_filename(panel)).write_text(
            render_detail(context, panel), encoding="utf-8")
    for asset in ("style.css", "app.js"):
        shutil.copyfile(TEMPLATES / asset, out / asset)
    print(f"wrote {out / 'index.html'} and {len(context['panels'])} detail pages")


if __name__ == "__main__":
    main()
