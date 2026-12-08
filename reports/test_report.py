from report.data import load
from report.render import build_context


def test_details_context_exposes_dataset_choices_and_keys():
    context = build_context(load("baseline.json"), load("grf.json"))

    assert {item["value"] for item in context["datasets"]} >= {
        "vimedner-umls-test-v4"
    }
    vimedner = next(
        panel for panel in context["panels"]
        if panel["name"].endswith("(ViMEDNER)")
    )
    assert vimedner["dataset_key"] == "vimedner-umls-test-v4"
