"""Build the static results page from ``result/*.json``.

Three files, one job each:

* ``reports/templates/index.html`` - the page shell (placeholders only)
* ``reports/templates/style.css``  - the stylesheet, served next to the page
* this script                       - renders the tables and writes ``_site/``

Run by the Pages workflow; can also be run by hand:

    python reports/build_report.py --out reports/_site
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "reports" / "templates"


def load(name: str) -> dict:
    with (ROOT / "result" / name).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def num(value, *, win: bool = False, bar: bool = True) -> str:
    """A metric cell: mono value, a thin magnitude rule, optional best mark."""
    if not isinstance(value, (int, float)):
        return f'<td class="num">{esc(value)}</td>'
    width = max(0.0, min(100.0, float(value)))
    rule = (
        f'<span class="rule" aria-hidden="true"><i style="width:{width:.1f}%"></i></span>'
        if bar
        else ""
    )
    return f'<td class="num{" win" if win else ""}">{value:.2f}{rule}</td>'


def head(columns: list[tuple[str, str]]) -> str:
    cells = "".join(
        f'<th scope="col" class="{kind}">{esc(label)}</th>' for label, kind in columns
    )
    return f"<thead><tr>{cells}</tr></thead>"


def baseline_table(entry: dict) -> str:
    retrieval = entry["retrieval"]
    e2e = next(iter(entry["e2e"].values()))
    labels = ["ALL"] + [label for label in retrieval.get("by_label", {}) if label != "ALL"]
    rows = []
    for label in labels:
        if label == "ALL":
            r, e = retrieval, e2e
        else:
            r = retrieval["by_label"].get(label, {})
            e = e2e.get("by_label", {}).get(label, {})
        rows.append(
            "<tr>"
            f'<th scope="row">{esc(label)}</th>'
            f'<td class="num dim">{r.get("n", "")}</td>'
            + num(r.get("acc@1 %"))
            + num(r.get("acc@5 %"))
            + num(e.get("acc@1 %"))
            + num(e.get("acc@5 %"))
            + "</tr>"
        )
    return (
        '<table class="results">'
        "<caption>Baseline — truy xuất và end-to-end</caption>"
        + head([("Label", ""), ("n", "dim"), ("R@1", "num"),
                ("R@5", "num"), ("E2E@1", "num"), ("E2E@5", "num")])
        + "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def grf_table(entry: dict) -> str:
    retrieval, e2e = entry["retrieval"], entry["e2e"]
    rows = []
    for scenario in sorted(retrieval):
        r = retrieval[scenario]
        e = e2e.get(scenario, {})
        failures = e.get("failures")
        rows.append(
            "<tr>"
            f'<th scope="row" class="scenario">{esc(scenario)}</th>'
            f'<td class="num dim">{r.get("n", "")}</td>'
            + num(r.get("acc@1 %"))
            + num(r.get("acc@5 %"))
            + num(e.get("acc@1 %"))
            + num(e.get("acc@5 %"))
            + f'<td class="num dim">{"" if failures is None else failures}</td>'
            + "</tr>"
        )
    return (
        '<table class="results">'
        "<caption>GRF — từng kịch bản</caption>"
        + head([("Scenario", "scenario"), ("n", "dim"), ("R@1", "num"),
                ("R@5", "num"), ("E2E@1", "num"), ("E2E@5", "num"), ("fail", "dim")])
        + "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def summary(baseline: dict, grf: dict, encoders: list[str]) -> str:
    prepared = []
    columns: dict[str, list[float]] = {"retr": [], "e2e1": [], "e2e5": []}
    for name in encoders:
        base = baseline["encoders"].get(name)
        if base is None:
            continue
        b_ret = base["retrieval"].get("acc@1 %")
        b_e2e = next(iter(base["e2e"].values()))
        b_e1, b_e5 = b_e2e.get("acc@1 %"), b_e2e.get("acc@5 %")
        best_scenario, best = None, None
        for scenario, item in grf["encoders"].get(name, {}).get("e2e", {}).items():
            if best is None or item.get("acc@1 %", -1) > best.get("acc@1 %", -1):
                best_scenario, best = scenario, item
        prepared.append((name, base.get("dataset", ""), b_ret, b_e1, b_e5, best_scenario, best))
        for key, value in (("retr", b_ret), ("e2e1", b_e1), ("e2e5", b_e5)):
            if isinstance(value, (int, float)):
                columns[key].append(value)
    tops = {key: max(values) if values else None for key, values in columns.items()}

    rows = []
    for name, dataset, b_ret, b_e1, b_e5, best_scenario, best in prepared:
        best_value = best.get("acc@1 %") if best else None
        rows.append(
            "<tr>"
            f'<th scope="row"><span class="encoder">{esc(name)}</span>'
            f'<span class="dataset">{esc(dataset)}</span></th>'
            + num(b_ret, win=b_ret == tops["retr"])
            + num(b_e1, win=b_e1 == tops["e2e1"])
            + num(b_e5, win=b_e5 == tops["e2e5"])
            + f'<td class="best"><span class="scenario">{esc(best_scenario or "")}</span>'
              f'<span class="bestnum">{"" if best_value is None else f"{best_value:.2f}"}</span></td>'
            + "</tr>"
        )
    return (
        '<table class="results summary">'
        "<caption>So sánh encoder — baseline và kịch bản GRF tốt nhất</caption>"
        + head([("Encoder", ""), ("Baseline R@1", "num"),
                ("Baseline E2E@1", "num"), ("Baseline E2E@5", "num"),
                ("GRF tốt nhất", "best")])
        + "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/_site", help="output directory")
    args = parser.parse_args()

    baseline = load("baseline.json")
    grf = load("grf.json")
    encoders = list(baseline["encoders"])
    for name in grf["encoders"]:
        if name not in encoders:
            encoders.append(name)

    n_primary = next(
        (entry["retrieval"].get("n") for entry in baseline["encoders"].values()
         if entry.get("dataset", "").startswith("translated")),
        None,
    )
    generated = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    sections = []
    for name in encoders:
        parts = [f"<h2>{esc(name)}</h2>"]
        dataset = baseline["encoders"].get(name, {}).get("dataset") or \
            grf["encoders"].get(name, {}).get("dataset")
        parts.append(f'<span class="dataset">{esc(dataset or "")}</span>')
        if name in baseline["encoders"]:
            parts.append(baseline_table(baseline["encoders"][name]))
        if name in grf["encoders"]:
            parts.append(grf_table(grf["encoders"][name]))
        sections.append("<section>" + "".join(parts) + "</section>")

    page = (
        (TEMPLATES / "index.html").read_text(encoding="utf-8")
        .replace("__SUMMARY__", "<section>" + summary(baseline, grf, encoders) + "</section>")
        .replace("__SECTIONS__", "\n".join(sections))
        .replace("__GENERATED__", generated)
        .replace("__N__", str(n_primary) if n_primary else "—")
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    shutil.copyfile(TEMPLATES / "style.css", out / "style.css")
    print(f"wrote {out / 'index.html'} and {out / 'style.css'}")


if __name__ == "__main__":
    main()
