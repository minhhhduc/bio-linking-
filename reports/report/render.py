"""Build the page context and render it with Jinja2."""

from __future__ import annotations

import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .data import METRICS, ROOT, TEMPLATES, best_scenario, encoder_names, load, primary_n
from .parts import digest, slug

import re

TABLE_KEYS = ("label", "n", "r1", "r5", "e1", "e5")

_E2E_KEY = re.compile(r"^grf_(.+?)_n[0-9]+_k[0-9]+$")


def e2e_by_scenario(entry: dict) -> dict:
    """Map e2e file keys (grf_<scenario>_n5_k5) back to the scenario name."""
    out = {}
    for key, value in entry.get("e2e", {}).items():
        match = _E2E_KEY.match(key)
        out[match.group(1) if match else key] = value
    return out

SHORT_NAMES = {
    "SapBERT-from-PubMedBERT-fulltext": "SapBERT-PubMedBERT",
    "SapBERT-UMLS-2020AB-all-lang-from-XLMR-large": "SapBERT-UMLS-XLMR",
}

SCENARIO_ORDER = ("none_vector", "none_rrf", "def_vector", "def_rrf",
                  "syn_vector", "syn_rrf", "std_vector", "std_rrf",
                  "all_vector", "all_rrf")
STAGES = (("retrieval", "Truy xuất (trước rerank)"),
          ("e2e", "End-to-end (sau rerank)"))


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

    heat: dict[str, dict[str, list[dict]]] = {key: {} for _field, key, _label in METRICS}
    for field, key, _label in METRICS:
        for stage, _stage_label in STAGES:
            cells = []
            for name in encoders:
                base = baseline["encoders"].get(name)
                entry = grf["encoders"].get(name)
                if base is not None:
                    source = base["retrieval"] if stage == "retrieval"                         else next(iter(base["e2e"].values()))
                    value = source.get(field)
                    if isinstance(value, (int, float)):
                        cells.append({"x": name, "y": "baseline", "v": value})
                if entry is None:
                    continue
                source = entry.get("retrieval", {}) if stage == "retrieval"                     else e2e_by_scenario(entry)
                for scenario in SCENARIO_ORDER:
                    item = source.get(scenario)
                    value = item.get(field) if item else None
                    if isinstance(value, (int, float)):
                        cells.append({"x": name, "y": scenario, "v": value})
            heat[key][stage] = cells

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
        "heat": heat,
        "stages": [{"key": key, "label": label} for key, label in STAGES],
        "scenario_order": ("baseline",) + SCENARIO_ORDER,
        "panels": panels,
        "tabs": [{"key": slug(name), "name": name} for name in encoders],
        "summary": summary,
        "tops": tops,
        "style_version": digest("style.css"),
        "app_version": digest("app.js"),
        "chart_data": {
            "heat": heat,
            "scenarios": {p["key"]: p["scenarios"] for p in panels if p["scenarios"]},
            "encoders": encoders,
            "short": {name: SHORT_NAMES.get(name, name) for name in encoders},
            "order": ["baseline"] + list(SCENARIO_ORDER),
        },
    }


def render(context: dict) -> str:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(("html", "j2")),
    )
    return env.get_template("index.html.j2").render(**context)
