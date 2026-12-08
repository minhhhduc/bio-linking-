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

def dataset_label(dataset: str) -> str:
    if dataset.startswith("translated"):
        return "Bộ dịch bằng Qwen3-32B"
    if dataset.startswith("original"):
        return "Bộ gốc — không dịch"
    return dataset


def canonical_dataset(dataset: str) -> str:
    if dataset.startswith("translated"):
        return "test_fixed_verified_gold_revised_translated"
    if dataset.startswith("original"):
        return "test_fixed_verified_gold_revised"
    if dataset == "vimedner_umls_test_v4":
        return "vimedner_umls_test_v4_translated"
    return dataset


def dataset_label(dataset: str) -> str:
    labels = {
        "test_fixed_verified_gold_revised": "test_fixed_verified_gold_revised (bộ gốc)",
        "test_fixed_verified_gold_revised_translated": "test_fixed_verified_gold_revised_translated (bộ dịch)",
        "vimedner_umls_test_v4_translated": "vimedner_umls_test_v4_translated (ViMEDNER dịch)",
    }
    return labels.get(dataset, dataset)


SCENARIO_ORDER = ("none_vector", "none_rrf", "def_vector", "def_rrf",
                  "syn_vector", "syn_rrf", "std_vector", "std_rrf",
                  "all_vector", "all_rrf")
STAGES = (("retrieval", "ranking"), ("e2e", "reranking"))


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
    retrieval, e2e = entry["retrieval"], e2e_by_scenario(entry)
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

    def dataset_of(name: str) -> str:
        base = baseline["encoders"].get(name)
        entry = grf["encoders"].get(name)
        return canonical_dataset(
            (base or {}).get("dataset") or (entry or {}).get("dataset") or ""
        )

    def points_for(names: list[str]) -> dict[str, list[dict]]:
        points: dict[str, list[dict]] = {}
        for stage in ("retrieval", "e2e"):
            for field, key, _label in METRICS:
                cells = []
                for name in names:
                    base = baseline["encoders"].get(name)
                    entry = grf["encoders"].get(name)
                    if base is not None:
                        source = base["retrieval"] if stage == "retrieval"                             else next(iter(base["e2e"].values()))
                        value = source.get(field)
                        if isinstance(value, (int, float)):
                            cells.append({"y": "baseline", "x": name, "v": value})
                    if entry is None:
                        continue
                    source = entry.get("retrieval", {}) if stage == "retrieval"                         else e2e_by_scenario(entry)
                    for scenario in SCENARIO_ORDER:
                        item = source.get(scenario)
                        value = item.get(field) if item else None
                        if isinstance(value, (int, float)):
                            cells.append({"y": scenario, "x": name, "v": value})
                points[f"{stage}-{key}"] = cells
        return points

    groups: dict[str, list[str]] = {}
    for name in encoders:
        groups.setdefault(dataset_of(name), []).append(name)

    group_data = [
        {
            "key": slug(dataset) or "dataset",
            "dataset": dataset_label(dataset),
            "encoders": names,
            "points": points_for(names),
        }
        for dataset, names in groups.items()
    ]
    datasets = [
        {"value": slug(dataset), "label": dataset_label(dataset)}
        for dataset in groups
    ]
    summary_group = {"encoders": encoders, "points": points_for(encoders)}
    panels = []
    for name in encoders:
        base = baseline["encoders"].get(name)
        entry = grf["encoders"].get(name)
        scenario_rows = {}
        if entry:
            base_values = {
                "retrieval": (base or {}).get("retrieval", {}),
                "e2e": next(iter(base["e2e"].values())) if base else {},
            }
            sources = {"retrieval": entry.get("retrieval", {}),
                       "e2e": e2e_by_scenario(entry)}
            for stage in ("retrieval", "e2e"):
                for field, key, _label in METRICS:
                    rows = sorted(
                        ({"scenario": scenario, "value": item.get(field),
                          "failures": item.get("failures") or 0}
                         for scenario, item in sources[stage].items()
                         if isinstance(item.get(field), (int, float))),
                        key=lambda row: row["value"],
                        reverse=True,
                    )
                    baseline_value = base_values[stage].get(field)
                    if isinstance(baseline_value, (int, float)):
                        rows.insert(0, {"scenario": "baseline", "value": baseline_value,
                                        "failures": 0})
                    scenario_rows[f"{stage}-{key}"] = rows
        panels.append({
            "key": slug(name),
            "name": name,
            "dataset": dataset_label(dataset_of(name)),
            "dataset_key": slug(dataset_of(name)),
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
            "name": name, "dataset": dataset_label(canonical_dataset(base.get("dataset", ""))),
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
        "stages": [{"key": "retrieval", "label": "ranking"},
                   {"key": "e2e", "label": "reranking"}],
        "groups": group_data,
        "datasets": datasets,
        "summary_group": summary_group,
        "panels": panels,
        "tabs": [{"key": slug(name), "name": name} for name in encoders],
        "summary": summary,
        "tops": tops,
        "style_version": digest("style.css"),
        "app_version": digest("app.js"),
        "chart_data": {
            "groups": group_data,
        "summary_group": summary_group,
            "scenarios": {p["key"]: p["scenarios"] for p in panels if p["scenarios"]},
            "encoders": encoders,
            "order": ["baseline"] + list(SCENARIO_ORDER),
        },
    }


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(("html", "j2")),
    )


def render_compare(context: dict) -> str:
    return _env().get_template("compare.html.j2").render(page="compare", **context)


def render_details(context: dict) -> str:
    return _env().get_template("details.html.j2").render(page="details", **context)
