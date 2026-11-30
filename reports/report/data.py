"""Result files and the lookups the page needs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RESULT = ROOT / "result"
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"

METRICS = (("acc@1 %", "1", "reranking acc@1"), ("acc@5 %", "5", "reranking acc@5"))


def load(name: str) -> dict:
    with (RESULT / name).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def encoder_names(baseline: dict, grf: dict) -> list[str]:
    names = list(baseline["encoders"])
    for name in grf["encoders"]:
        if name not in names:
            names.append(name)
    return names


def best_scenario(entry: dict, metric: str):
    """The GRF scenario with the highest ``metric`` (name, entry)."""
    items = entry.get("e2e", {}).items()
    return max(items, key=lambda item: item[1].get(metric, -1), default=(None, None))


def primary_n(baseline: dict):
    return next(
        (entry["retrieval"].get("n") for entry in baseline["encoders"].values()
         if entry.get("dataset", "").startswith("translated")),
        None,
    )
