"""Build the static results page from ``result/*.json``.

Stdlib only: reads the two result files, writes one self-contained HTML file.
Run by the Pages workflow; can also be run by hand:

    python reports/build_report.py --out reports/_site
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name: str) -> dict:
    with (ROOT / "result" / name).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def fmt(value) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else html.escape(str(value))


def metric(value, *, bars: bool = True) -> str:
    """A value with a thin magnitude bar (0-100), both in one table cell."""
    if not isinstance(value, (int, float)):
        return f"<td>{html.escape(str(value))}</td>"
    width = max(0.0, min(100.0, float(value)))
    bar = (
        f'<span class="bar" aria-hidden="true"><span style="width:{width:.1f}%"></span></span>'
        if bars
        else ""
    )
    return f'<td class="num">{value:.2f}{bar}</td>'


def head(columns: list[str]) -> str:
    cells = "".join(f'<th scope="col">{html.escape(c)}</th>' for c in columns)
    return f"<thead><tr>{cells}</tr></thead>"


def baseline_section(entry: dict) -> str:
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
            f'<th scope="row">{html.escape(label)}</th>'
            f'<td class="num">{r.get("n", "")}</td>'
            + metric(r.get("acc@1 %"))
            + metric(r.get("acc@5 %"))
            + metric(e.get("acc@1 %"))
            + metric(e.get("acc@5 %"))
            + "</tr>"
        )
    return (
        '<table class="results">'
        "<caption>Baseline — retrieval vs. end-to-end</caption>"
        + head(["Label", "n", "R@1 acc", "R@5 acc", "E2E acc@1", "E2E acc@5"])
        + "<tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def grf_section(entry: dict) -> str:
    retrieval = entry["retrieval"]
    e2e = entry["e2e"]
    scenarios = sorted(retrieval)
    rows = []
    for scenario in scenarios:
        r = retrieval[scenario]
        e = e2e.get(scenario, {})
        failures = e.get("failures")
        rows.append(
            "<tr>"
            f'<th scope="row">{html.escape(scenario)}</th>'
            f'<td class="num">{r.get("n", "")}</td>'
            + metric(r.get("acc@1 %"))
            + metric(r.get("acc@5 %"))
            + metric(e.get("acc@1 %"))
            + metric(e.get("acc@5 %"))
            + f'<td class="num">{"" if failures is None else failures}</td>'
            + "</tr>"
        )
    return (
        '<table class="results">'
        "<caption>GRF — retrieval vs. end-to-end, per scenario</caption>"
        + head(["Scenario", "n", "R@1 acc", "R@5 acc", "E2E acc@1", "E2E acc@5", "fail"])
        + "<tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def summary_row(name: str, base: dict, grf: dict) -> str:
    b_ret = base["retrieval"]
    b_e2e = next(iter(base["e2e"].values()))
    grf_e2e = grf["e2e"]
    best_scenario, best = None, None
    for scenario, entry in grf_e2e.items():
        if best is None or entry.get("acc@1 %", -1) > best.get("acc@1 %", -1):
            best_scenario, best = scenario, entry
    best_cell = (
        f"{html.escape(best_scenario)}<br><strong>{best.get('acc@1 %', 0):.2f}</strong>"
        if best
        else ""
    )
    return (
        "<tr>"
        f'<th scope="row">{html.escape(name)}</th>'
        + metric(b_ret.get("acc@1 %"))
        + metric(b_e2e.get("acc@1 %"))
        + metric(b_e2e.get("acc@5 %"))
        + f'<td class="best">{best_cell}</td>'
        + "</tr>"
    )


TEMPLATE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kết quả thực nghiệm — GRF entity linking</title>
<style>
  :root {{
    color-scheme: light dark;
    --surface: #ffffff;
    --surface-muted: #f4f5f7;
    --ink: #1b1f24;
    --ink-muted: #5b6470;
    --line: #e3e6ea;
    --accent: #2563eb;
    --track: #e8ebf0;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --surface: #14171b;
      --surface-muted: #1b1f24;
      --ink: #e8eaed;
      --ink-muted: #a3abb5;
      --line: #2a2f36;
      --accent: #7aa2ff;
      --track: #2a2f36;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px 16px 64px;
    background: var(--surface); color: var(--ink);
    font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }}
  main {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  h2 {{ font-size: 18px; margin: 0 0 2px; }}
  p.meta {{ color: var(--ink-muted); margin: 0 0 28px; }}
  section.card {{
    background: var(--surface-muted); border: 1px solid var(--line);
    border-radius: 12px; padding: 20px; margin: 0 0 24px;
  }}
  section.card > p {{ color: var(--ink-muted); margin: 0 0 14px; }}
  table.results {{ width: 100%; border-collapse: collapse; margin: 0 0 20px; background: var(--surface); border-radius: 8px; overflow: hidden; }}
  table.results:last-child {{ margin-bottom: 0; }}
  caption {{ text-align: left; font-weight: 600; padding: 10px 12px; background: var(--surface); }}
  th, td {{ padding: 8px 12px; border-top: 1px solid var(--line); text-align: left; white-space: nowrap; }}
  thead th {{ color: var(--ink-muted); font-weight: 600; font-size: 13px; }}
  tbody th {{ font-weight: 500; }}
  td.num {{ font-variant-numeric: tabular-nums; text-align: right; min-width: 92px; }}
  td.best {{ white-space: normal; text-align: left; }}
  .bar {{ display: block; height: 4px; margin-top: 4px; border-radius: 2px; background: var(--track); overflow: hidden; }}
  .bar span {{ display: block; height: 100%; border-radius: 2px; background: var(--accent); }}
  footer {{ color: var(--ink-muted); font-size: 13px; margin-top: 8px; }}
  @media (max-width: 640px) {{
    body {{ padding: 20px 10px 40px; }}
    section.card {{ padding: 12px; }}
    th, td {{ padding: 6px 8px; font-size: 13px; }}
  }}
</style>
</head>
<body>
<main>
<h1>Kết quả thực nghiệm — GRF cho biomedical entity linking</h1>
<p class="meta">Sinh tự động từ <code>result/baseline.json</code> và <code>result/grf.json</code> · {generated}</p>

<section class="card">
<h2>Tổng quan</h2>
<p>Retrieval và end-to-end tốt nhất của baseline, cùng kịch bản GRF có E2E acc@1 cao nhất.</p>
<table class="results">
<caption>So sánh encoder</caption>
{summary_head}
<tbody>{summary_rows}</tbody>
</table>
</section>

{sections}

<footer>R@k / acc@k tính trên bộ gold đã dịch (n=959) trừ khi encoder ghi "original (not translated)".</footer>
</main>
</body>
</html>
"""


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

    import datetime

    generated = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    summary_rows = "".join(
        summary_row(
            name,
            baseline["encoders"][name],
            grf["encoders"].get(name, {"e2e": {}}),
        )
        for name in encoders
        if name in baseline["encoders"]
    )
    summary_head = head(["Encoder", "Baseline retr acc@1", "Baseline E2E acc@1", "Baseline E2E acc@5", "Best GRF scenario (E2E acc@1)"])

    sections = []
    for name in encoders:
        parts = [f"<h2>{html.escape(name)}</h2>"]
        dataset = baseline["encoders"].get(name, {}).get("dataset") or grf["encoders"].get(name, {}).get("dataset")
        if dataset:
            parts.append(f"<p>{html.escape(dataset)}</p>")
        if name in baseline["encoders"]:
            parts.append(baseline_section(baseline["encoders"][name]))
        if name in grf["encoders"]:
            parts.append(grf_section(grf["encoders"][name]))
        sections.append('<section class="card">' + "".join(parts) + "</section>")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(
        TEMPLATE.format(generated=generated, summary_head=summary_head, summary_rows=summary_rows,
                        sections="\n".join(sections)),
        encoding="utf-8",
    )
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    main()
