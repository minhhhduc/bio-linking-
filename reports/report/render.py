"""Build the page context and render it with Jinja2."""

from __future__ import annotations

import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .data import METRICS, ROOT, TEMPLATES, best_scenario, encoder_names, load, primary_n
from .parts import digest, slug

TABLE_KEYS = ("label", "n", "r1", "r5", "e1", "e5")


def baseline_rows(entry: dict) -> list[dict]:
    retrieval = entry["retrieval"]
    e2e = next(iter(entry["e2e"].values()))
    labels = ["ALL"] + [label for label in retrieval.get("by_label", {}) if label != "ALL"]
    rows = []
    for label in labels:
        r = retrieval if label == "ALL" else retrieval["by_label"].get(label, {})
        e = e2e if label == "ALL" else e2e.get("by_label", {}).get(label, {})
        rows.append({
            "label": label, "n": r.get("n", ""),
            "r1": r.get("acc@1 %"), "r5": r.get("acc@5 %"),
            "e1": e.get("acc@1 %"), "e5": e.get("acc@5 %"),
        })
    return rows


def grf_rows(entry: dict) -> list[dict]:
    retrieval, e2e = entry["retrieval"], entry["e2e"]
    rows = []
    for scenario in sorted(retrieval):
        r = retrieval[scenario]
        e = e2e.get(scenario, {})
        rows.append({
            "scenario": scenario, "n": r.get("n", ""),
            "r1": r.get("acc@1 %"), "r5": r.get("acc@5 %"),
            "e1": e.get("acc@1 %"), "e5": e.get("acc@5 %"),
            "fail": "" if e.get("failures") is None else e["failures"],
        })
    return rows


def build_context(baseline: dict, grf: dict) -> dict:
    encoders = encoder_names(baseline, grf)
    metrics = [{"key": key, "label": label, "field": field}
               for field, key, label in METRICS]

    overview = []
    for field, key, label in METRICS:
        rows = []
        for name in encoders:
            base = baseline["encoders"].get(name)
            if base is None:
                continue
            b_value = next(iter(base["e2e"].values())).get(field)
            scenario, item = best_scenario(grf["encoders"].get(name, {}), field)
            g_value = item.get(field) if item else None
            rows.append({
                "name": name,
                "dataset": base.get("dataset", ""),
                "scenario": scenario or "",
                "baseline": b_value,
                "grf": g_value,
                "delta": (g_value - b_value) if isinstance(b_value, (int, float))
                         and isinstance(g_value, (int, float)) else None,
            })
        overview.append({"key": key, "label": label, "rows": rows})

    panels = []
    for name in encoders:
        base = baseline["encoders"].get(name)
        entry = grf["encoders"].get(name)
        scenario_rows = {}
        if entry:
            for field, key, _label in METRICS:
                scenario_rows[key] = sorted(
                    ({"scenario": scenario, "value": item.get(field),
                      "failures": item.get("failures") or 0}
                     for scenario, item in entry["e2e"].items()
                     if isinstance(item.get(field), (int, float))),
                    key=lambda row: row["value"],
                    reverse=True,
                )
        panels.append({
            "key": slug(name),
            "name": name,
            "dataset": (base or {}).get("dataset") or (entry or {}).get("dataset") or "",
            "baseline_rows": baseline_rows(base) if base else [],
            "grf_rows": grf_rows(entry) if entry else [],
            "scenarios": scenario_rows,
        })

    summary = []
    columns = {"retr": [], "e1": [], "e5": []}
    for name in encoders:
        base = baseline["encoders"].get(name)
        if base is None:
            continue
        b_e2e = next(iter(base["e2e"].values()))
        row = {
            "name": name, "dataset": base.get("dataset", ""),
            "retr": base["retrieval"].get("acc@1 %"),
            "e1": b_e2e.get("acc@1 %"), "e5": b_e2e.get("acc@5 %"),
        }
        for key in columns:
            if isinstance(row[key], (int, float)):
                columns[key].append(row[key])
        summary.append(row)
    tops = {key: max(values) if values else None for key, values in columns.items()}

    return {
        "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n": primary_n(baseline) or "—",
        "encoders": encoders,
        "metrics": metrics,
        "overview": overview,
        "panels": panels,
        "tabs": [{"key": slug(name), "name": name} for name in encoders],
        "summary": summary,
        "tops": tops,
        "style_version": digest("style.css"),
        "app_version": digest("app.js"),
        "chart_data": {
            "overview": {m["key"]: m["rows"] for m in overview},
            "scenarios": {p["key"]: p["scenarios"] for p in panels if p["scenarios"]},
        },
    }


def render(context: dict) -> str:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(("html", "j2")),
    )
    return env.get_template("index.html.j2").render(**context)
