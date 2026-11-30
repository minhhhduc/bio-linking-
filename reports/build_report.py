"""Build the static results page from ``result/*.json``.

Files, one job each:

* ``reports/templates/index.html`` - shell and placeholders
* ``reports/templates/style.css``  - stylesheet, served next to the page
* ``reports/templates/app.js``     - tabs, metric switch, tooltip
* this script                       - renders charts/tables into ``_site/``

Run by the Pages workflow; can also be run by hand:

    python reports/build_report.py --out reports/_site
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "reports" / "templates"

METRICS = (("acc@1 %", "1", "E2E acc@1"), ("acc@5 %", "5", "E2E acc@5"))


def load(name: str) -> dict:
    with (ROOT / "result" / name).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "encoder"


def digest(name: str) -> str:
    """Content hash so a deploy never serves a cached older stylesheet."""
    return hashlib.sha256((TEMPLATES / name).read_bytes()).hexdigest()[:10]


def num(value, *, win: bool = False) -> str:
    if not isinstance(value, (int, float)):
        return f'<td class="num">{esc(value)}</td>'
    return f'<td class="num{" win" if win else ""}">{value:.2f}</td>'


def head(columns: list[tuple[str, str]]) -> str:
    cells = "".join(f'<th scope="col" class="{kind}">{esc(label)}</th>' for label, kind in columns)
    return f"<thead><tr>{cells}</tr></thead>"


def bar(value: float, series: str, tip: str, label: str | None = None) -> str:
    width = max(0.0, min(100.0, float(value)))
    text = label if label is not None else f"{value:.2f}"
    return (
        '<div class="bar-track">'
        f'<div class="bar {series}" style="width:{width:.1f}%" data-tip="{esc(tip)}"'
        f' tabindex="0" role="img" aria-label="{esc(tip)}">'
        f'<span class="val">{esc(text)}</span>'
        "</div></div>"
    )


def axis(kind: str = "") -> str:
    return (f'<div class="axis{" " + kind if kind else ""}"><span>0</span><span>25</span><span>50</span>'
            '<span>75</span><span>100</span></div>')

LEGEND = ('<div class="legend">'
          '<span class="key"><span class="dot a"></span>Baseline</span>'
          '<span class="key"><span class="dot b"></span>GRF tốt nhất</span>'
          '<span class="key dim-key">số bên phải: GRF − baseline</span>'
          "</div>")


def best_scenario(entry: dict, metric: str):
    items = entry.get("e2e", {}).items()
    return max(items, key=lambda item: item[1].get(metric, -1), default=(None, None))


def metric_dumbbell(baseline: dict, grf: dict, encoders: list[str], metric: str, label: str) -> str:
    """Before -> after per encoder: two dots on one 0-100 scale, delta at right."""
    rows = []
    for name in encoders:
        base = baseline["encoders"].get(name)
        if base is None:
            continue
        dataset = base.get("dataset", "")
        b_value = next(iter(base["e2e"].values())).get(metric)
        scenario, item = best_scenario(grf["encoders"].get(name, {}), metric)
        g_value = item.get(metric) if item else None
        parts = []
        if isinstance(b_value, (int, float)):
            parts.append(
                f'<span class="dot a" style="left:{max(0.0, min(100.0, b_value)):.2f}%"'
                f' data-tip="{esc(f"{name} · baseline {label} {b_value:.2f}")}"'
                f' tabindex="0" role="img" aria-label="{esc(f"{name} · baseline {label} {b_value:.2f}")}"></span>'
            )
        if isinstance(g_value, (int, float)):
            parts.append(
                f'<span class="dot b" style="left:{max(0.0, min(100.0, g_value)):.2f}%"'
                f' data-tip="{esc(f"{name} · {scenario} · {label} {g_value:.2f}")}"'
                f' tabindex="0" role="img" aria-label="{esc(f"{name} · {scenario} · {label} {g_value:.2f}")}"></span>'
            )
        if isinstance(b_value, (int, float)) and isinstance(g_value, (int, float)):
            lo, hi = sorted((b_value, g_value))
            parts.append(
                f'<span class="link" style="left:{max(0.0, lo):.2f}%;width:{min(100.0, hi) - max(0.0, lo):.2f}%"></span>'
            )
            delta = g_value - b_value
            readout = (f'<b>{b_value:.2f}</b> → <b>{g_value:.2f}</b> '
                       f'<span class="sign">{delta:+.2f}</span>')
        elif isinstance(b_value, (int, float)):
            readout = f"<b>{b_value:.2f}</b> → —"
        else:
            readout = "—"
        scenario_note = (
            f'<span class="grf-name">{esc(scenario)}</span>' if scenario else ""
        )
        rows.append(
            '<div class="chart-row dumbrow">'
            f'<div class="who">{esc(name)}<span>{esc(dataset)}</span>{scenario_note}</div>'
            f'<div class="plot dumb">{"".join(parts)}</div>'
            f'<div class="readout">{readout}</div>'
            "</div>"
        )
    return (
        '<figure class="chart">'
        f"<figcaption>{label} — baseline so với kịch bản GRF tốt nhất theo chính chỉ số này.</figcaption>"
        + LEGEND
        + f'<div class="chart-rows">{"".join(rows)}</div>'
        + axis("dumb-axis") +
        "</figure>"
    )


def scenario_chart(entry: dict, metric: str, key: str, label: str, hidden: bool) -> str:
    items = sorted(entry["e2e"].items(), key=lambda item: item[1].get(metric, -1), reverse=True)
    rows = []
    for scenario, item in items:
        value = item.get(metric)
        if not isinstance(value, (int, float)):
            continue
        failures = item.get("failures") or 0
        tip = f"{scenario} · {label} {value:.2f}" + (f" · {failures} lỗi re-rank" if failures else "")
        text = f"{value:.2f}" + (f" ×{failures}" if failures else "")
        rows.append(
            '<div class="chart-row">'
            f'<div class="who"><span class="scenario">{esc(scenario)}</span></div>'
            f'<div class="plot">{bar(value, "b", tip, text)}</div>'
            "</div>"
        )
    return (
        f'<figure class="chart" data-metric="{key}"{" hidden" if hidden else ""}>'
        f"<figcaption>{label} theo từng kịch bản GRF, xếp giảm dần.</figcaption>"
        f'<div class="chart-rows">{"".join(rows)}</div>'
        + axis() +
        "</figure>"
    )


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
            + num(r.get("acc@1 %")) + num(r.get("acc@5 %"))
            + num(e.get("acc@1 %")) + num(e.get("acc@5 %"))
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
            + num(r.get("acc@1 %")) + num(r.get("acc@5 %"))
            + num(e.get("acc@1 %")) + num(e.get("acc@5 %"))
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


def summary_table(baseline: dict, grf: dict, encoders: list[str]) -> str:
    prepared, columns = [], {"retr": [], "e2e1": [], "e2e5": []}
    for name in encoders:
        base = baseline["encoders"].get(name)
        if base is None:
            continue
        b_ret = base["retrieval"].get("acc@1 %")
        b_e2e = next(iter(base["e2e"].values()))
        b_e1, b_e5 = b_e2e.get("acc@1 %"), b_e2e.get("acc@5 %")
        prepared.append((name, base.get("dataset", ""), b_ret, b_e1, b_e5,
                         best_scenario(grf["encoders"].get(name, {}), "acc@1 %")))
        for key, value in (("retr", b_ret), ("e2e1", b_e1), ("e2e5", b_e5)):
            if isinstance(value, (int, float)):
                columns[key].append(value)
    tops = {key: max(values) if values else None for key, values in columns.items()}

    rows = []
    for name, dataset, b_ret, b_e1, b_e5, (scenario, item) in prepared:
        best_value = item.get("acc@1 %") if item else None
        rows.append(
            "<tr>"
            f'<th scope="row">{esc(name)}<span class="dataset">{esc(dataset)}</span></th>'
            + num(b_ret, win=b_ret == tops["retr"])
            + num(b_e1, win=b_e1 == tops["e2e1"])
            + num(b_e5, win=b_e5 == tops["e2e5"])
            + f'<td class="best"><span class="scenario">{esc(scenario or "")}</span>'
              f'<span class="bestnum">{"" if best_value is None else f"{best_value:.2f}"}</span></td>'
            + "</tr>"
        )
    return (
        '<table class="results">'
        "<caption>Baseline theo encoder — gạch chân là giá trị tốt nhất mỗi cột</caption>"
        + head([("Encoder", ""), ("Baseline R@1", "num"),
                ("Baseline E2E@1", "num"), ("Baseline E2E@5", "num"),
                ("GRF tốt nhất (E2E@1)", "best")])
        + "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def tabs(encoders: list[str]) -> str:
    items = ['<button role="tab" id="tab-overview" aria-controls="panel-overview" '
             'aria-selected="true" data-tab="overview">So sánh</button>']
    for name in encoders:
        key = slug(name)
        items.append(
            f'<button role="tab" id="tab-{key}" aria-controls="panel-{key}" '
            f'aria-selected="false" data-tab="{key}">{esc(name)}</button>'
        )
    return "".join(items)


def build_panels(baseline: dict, grf: dict, encoders: list[str]) -> str:
    panels = [
        '<section class="panel" id="panel-overview" role="tabpanel" aria-labelledby="tab-overview">'
        + "".join(metric_dumbbell(baseline, grf, encoders, metric, label)
                  for metric, _key, label in METRICS)
        + '<details class="tables"><summary>Bảng baseline theo encoder</summary>'
        + summary_table(baseline, grf, encoders)
        + "</details></section>"
    ]
    for name in encoders:
        key = slug(name)
        base = baseline["encoders"].get(name)
        entry = grf["encoders"].get(name)
        dataset = (base or {}).get("dataset") or (entry or {}).get("dataset") or ""
        parts = [
            f'<section class="panel" id="panel-{key}" role="tabpanel" aria-labelledby="tab-{key}" hidden>',
            f"<h2>{esc(name)}</h2>",
            f'<span class="dataset">{esc(dataset)}</span>',
        ]
        if entry:
            parts.append(
                '<div class="seg" role="group" aria-label="Chỉ số">'
                '<button class="on" data-metric="1">acc@1</button>'
                '<button data-metric="5">acc@5</button></div>'
            )
            parts.append(scenario_chart(entry, "acc@1 %", "1", "E2E acc@1", False))
            parts.append(scenario_chart(entry, "acc@5 %", "5", "E2E acc@5", True))
        tables = []
        if base:
            tables.append(baseline_table(base))
        if entry:
            tables.append(grf_table(entry))
        if tables:
            parts.append('<details class="tables"><summary>Bảng số liệu đầy đủ</summary>'
                         + "".join(tables) + "</details>")
        parts.append("</section>")
        panels.append("".join(parts))
    return "".join(panels)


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

    page = (
        (TEMPLATES / "index.html").read_text(encoding="utf-8")
        .replace('href="style.css"', f'href="style.css?v={digest("style.css")}"')
        .replace('src="app.js"', f'src="app.js?v={digest("app.js")}"')
        .replace("__TABS__", tabs(encoders))
        .replace("__PANELS__", build_panels(baseline, grf, encoders))
        .replace("__GENERATED__", generated)
        .replace("__N__", str(n_primary) if n_primary else "—")
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    for asset in ("style.css", "app.js"):
        shutil.copyfile(TEMPLATES / asset, out / asset)
    print(f"wrote {out / 'index.html'} (+ style.css, app.js)")


if __name__ == "__main__":
    main()
