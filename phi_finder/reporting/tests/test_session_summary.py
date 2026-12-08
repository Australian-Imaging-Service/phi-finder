import json
from datetime import datetime

from phi_finder.reporting import session_summary


def _diff(rule_path="(0010,0010)", original="Alice", redacted="", removed=True,
          source="ps3.15", location=None, note=False, private=False):
    return {
        "name": "Patient's Name",
        "tag": rule_path.split("/")[-1],
        "location": location or "Patient's Name",
        "rule_path": rule_path,
        "rule_location": "Patient's Name",
        "original": original,
        "redacted": redacted,
        "removed": removed,
        "note": note,
        "private": private,
        "source": source,
    }


def test_rule_key_combines_path_source_and_action():
    assert session_summary.rule_key(_diff()) == "(0010,0010)|ps3.15|removed"
    assert session_summary.rule_key(_diff(removed=False)) == "(0010,0010)|ps3.15|emptied"
    assert session_summary.rule_key(
        _diff(removed=False, redacted="<PERSON>", source="ner")
    ) == "(0010,0010)|ner|replaced"


def test_rule_key_falls_back_to_tag_without_rule_path():
    diff = _diff()
    del diff["rule_path"]
    assert session_summary.rule_key(diff) == "(0010,0010)|ps3.15|removed"


def test_build_session_summary_groups_diffs_into_rules():
    diffs = [
        _diff(original="Alice"),
        _diff(original="Bob"),
        _diff(rule_path="(0008,1030)", original="Dr Smith study",
              redacted="<PERSON> study", removed=False, source="ner"),
    ]
    summary = session_summary.build_session_summary(
        diffs, n_images=3, session_id="S1", use_case="PS3.15",
        run_settings={"run_id": "abc", "phi_finder_version": "1.0"},
        generated_at=datetime(2026, 1, 2, 3, 4, 5),
    )

    assert summary["schema_version"] == session_summary.SCHEMA_VERSION
    assert summary["session_id"] == "S1"
    assert summary["run_id"] == "abc"
    assert summary["generated_at"] == "2026-01-02T03:04:05"
    assert summary["n_images"] == 3
    assert summary["run_settings"]["phi_finder_version"] == "1.0"

    rules = {r["key"]: r for r in summary["rules"]}
    assert set(rules) == {"(0010,0010)|ps3.15|removed", "(0008,1030)|ner|replaced"}
    name_rule = rules["(0010,0010)|ps3.15|removed"]
    assert name_rule["n_values"] == 2
    assert name_rule["action"] == "removed"
    assert [s["original"] for s in name_rule["samples"]] == ["Alice", "Bob"]
    assert rules["(0008,1030)|ner|replaced"]["samples"][0]["redacted"] == "<PERSON> study"
    # It must survive a JSON round trip unchanged.
    assert json.loads(json.dumps(summary)) == summary


def test_build_session_summary_caps_samples_but_counts_all():
    diffs = [_diff(original=f"name{i}") for i in range(50)]
    summary = session_summary.build_session_summary(
        diffs, n_images=50, session_id="S1", max_samples=20)
    rule = summary["rules"][0]
    assert rule["n_values"] == 50
    assert len(rule["samples"]) == 20
    assert len({s["original"] for s in rule["samples"]}) == 20


def test_build_session_summary_sampling_is_repeatable_per_session():
    diffs = [_diff(original=f"name{i}") for i in range(50)]
    first = session_summary.build_session_summary(diffs, 1, session_id="S1")
    again = session_summary.build_session_summary(diffs, 1, session_id="S1")
    assert first["rules"][0]["samples"] == again["rules"][0]["samples"]


def test_build_session_summary_with_no_diffs_has_no_rules():
    summary = session_summary.build_session_summary([], n_images=1, session_id="S1")
    assert summary["rules"] == []
    assert summary["run_id"] is None
