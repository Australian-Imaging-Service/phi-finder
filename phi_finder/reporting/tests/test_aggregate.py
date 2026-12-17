import json
import re
from datetime import datetime
from pathlib import Path

import pytest

from phi_finder.reporting import aggregate, session_summary


def _summary(session_id, rules, run_id=None, version="1.0", n_images=2):
    return {
        "schema_version": session_summary.SCHEMA_VERSION,
        "session_id": session_id,
        "run_id": run_id or f"run-{session_id}",
        "generated_at": "2026-01-01T00:00:00",
        "use_case": "PS3.15",
        "n_images": n_images,
        "run_settings": {"run_id": run_id or f"run-{session_id}",
                         "phi_finder_version": version},
        "rules": rules,
    }


def _rule(key="(0010,0010)|ps3.15|removed", n_values=1, samples=None,
          private=False, free_text=False):
    path, source, action = key.split("|")
    return {
        "key": key,
        "rule_path": path,
        "field": "Patient's Name",
        "location": "Patient's Name",
        "source": source,
        "action": action,
        "private": private,
        "free_text": free_text,
        "n_values": n_values,
        "samples": samples if samples is not None else [
            {"location": "Patient's Name", "original": "Alice", "redacted": ""}
        ],
    }


def _review_data(page):
    match = re.search(
        r'<script type="application/json" id="review-data">(.*?)</script>',
        page, re.S)
    return json.loads(match.group(1))


def test_project_aggregate_merges_rules_across_sessions():
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [_rule(n_values=2)]))
    project.add(_summary("S2", [_rule(n_values=3),
                                _rule("(0008,1030)|ner|replaced")]))
    project.add(_summary("S3", []))
    data = project.result()

    assert data["n_sessions"] == 3
    assert data["n_images"] == 6
    assert data["n_sessions_without_changes"] == 1
    rules = {r["key"]: r for r in data["rules"]}
    assert rules["(0010,0010)|ps3.15|removed"]["n_sessions"] == 2
    assert rules["(0010,0010)|ps3.15|removed"]["n_values"] == 5
    assert rules["(0008,1030)|ner|replaced"]["n_sessions"] == 1
    # NER rules are listed first: they need a person's judgement.
    assert data["rules"][0]["source"] == "ner"
    # Samples say which session they came from.
    assert {s["session_id"] for s in rules["(0010,0010)|ps3.15|removed"]["samples"]} \
        == {"S1", "S2"}


def test_project_aggregate_caps_samples_per_rule():
    project = aggregate.ProjectAggregate(max_samples=20)
    for i in range(30):
        samples = [{"location": "x", "original": f"v{i}-{j}", "redacted": ""}
                   for j in range(5)]
        project.add(_summary(f"S{i}", [_rule(n_values=5, samples=samples)]))
    rule = project.result()["rules"][0]
    assert rule["n_values"] == 150
    assert len(rule["samples"]) == 20


def test_project_aggregate_keeps_every_sample_without_a_cap():
    project = aggregate.ProjectAggregate(max_samples=None)
    for i in range(30):
        samples = [{"location": "x", "original": f"v{i}-{j}", "redacted": ""}
                   for j in range(5)]
        project.add(_summary(f"S{i}", [_rule(n_values=5, samples=samples)]))
    data = project.result()
    assert data["all_samples"] is True
    samples = data["rules"][0]["samples"]
    assert len(samples) == 150
    # In the order the sessions were added.
    assert [s["original"] for s in samples[:6]] == \
        ["v0-0", "v0-1", "v0-2", "v0-3", "v0-4", "v1-0"]
    page = aggregate.render_aggregate_html(data, aggregate_id="agg1")
    assert "from every session in the project" in page


def test_project_aggregate_groups_run_configurations():
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [], version="1.0"))
    project.add(_summary("S2", [], version="1.0"))
    project.add(_summary("S3", [], version="2.0"))
    configs = project.result()["configurations"]
    # run_id differs per session but is not part of the configuration.
    assert [c["n_sessions"] for c in configs] == [2, 1]
    assert configs[0]["settings"] == {"use_case": "PS3.15", "phi_finder_version": "1.0"}


def test_sessions_digest_changes_when_a_session_is_rerun():
    def digest(run_id):
        project = aggregate.ProjectAggregate()
        project.add(_summary("S1", []))
        project.add(_summary("S2", [], run_id=run_id))
        return project.result()["sessions_digest"]

    assert digest("a") == digest("a")
    assert digest("a") != digest("b")


def test_project_aggregate_lists_missing_sessions_up_to_a_cap():
    project = aggregate.ProjectAggregate()
    for i in range(aggregate._MAX_LISTED_SESSIONS + 5):
        project.add_missing(f"S{i}")
    data = project.result()
    assert data["n_sessions_without_summary"] == aggregate._MAX_LISTED_SESSIONS + 5
    assert len(data["sessions_without_summary"]) == aggregate._MAX_LISTED_SESSIONS


def test_render_has_accept_choice_per_rule_and_export_button():
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [_rule(), _rule("(0009,1001)|ner|replaced", private=True)]))
    page = aggregate.render_aggregate_html(
        project.result(), aggregate_id="agg1",
        generated_at=datetime(2026, 1, 2, 3, 4))

    assert page.startswith("<!DOCTYPE html>")
    assert page.count("<html") == 1
    assert "<th>Accept?</th>" in page
    for i in range(2):
        assert f'name="d{i}" value="accepted"' in page
        assert f'name="d{i}" value="rejected"' in page
    assert "Private (manufacturer-defined) fields" in page
    assert 'id="export"' in page
    assert "Alice" in page  # samples are shown in the page


def test_render_embeds_rules_without_samples_for_export():
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [_rule()]))
    data = project.result()
    page = aggregate.render_aggregate_html(data, aggregate_id="agg1")
    review = _review_data(page)

    assert review["header"]["aggregate_id"] == "agg1"
    assert review["header"]["sessions_digest"] == data["sessions_digest"]
    assert review["header"]["kind"] == "phi-finder-deidentification-decisions"
    assert [r["key"] for r in review["rules"]] == ["(0010,0010)|ps3.15|removed"]
    # The exported decisions carry no PHI.
    assert "samples" not in review["rules"][0]
    assert "Alice" not in json.dumps(review)


def test_render_escapes_values_and_cannot_break_out_of_script():
    samples = [{"location": "<b>", "original": "</script><x>", "redacted": ""}]
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [{**_rule(samples=samples), "field": "</script>"}]))
    page = aggregate.render_aggregate_html(project.result(), aggregate_id="a")

    assert "</script><x>" not in page
    assert "&lt;/script&gt;&lt;x&gt;" in page
    assert _review_data(page)["rules"][0]["field"] == "</script>"


def test_render_reports_sessions_without_summary():
    project = aggregate.ProjectAggregate()
    project.add_missing("OLD1")
    page = aggregate.render_aggregate_html(project.result(), aggregate_id="a")
    assert "Sessions not covered" in page
    assert "OLD1" in page
    assert "nothing to review" in page


class _FakeEntry:
    def __init__(self, path=None):
        self.item = path


class _FakeRow:
    def __init__(self, row_id, entries=None):
        self.id = row_id
        self.entries = dict(entries or {})
        self.frameset = None

    @property
    def entries_dict(self):
        return {(name, None): entry for name, entry in self.entries.items()}

    def entry(self, name):
        return self.entries[name]

    def create_entry(self, name, datatype):
        self.entries[name] = _FakeEntry()
        return self.entries[name]


class _FakeFrameset:
    def __init__(self, sessions):
        self.sessions = sessions

    def rows(self, frequency):
        assert frequency == "session"
        return iter(self.sessions)


def test_aggregate_reports_reads_summaries_and_uploads_page(tmp_path, monkeypatch):
    good = tmp_path / "s1.json"
    good.write_text(json.dumps(_summary("S1", [_rule()])), encoding="utf-8")
    bad = tmp_path / "s3.json"
    bad.write_text("not json", encoding="utf-8")
    sessions = [
        _FakeRow("S1", {session_summary.DEFAULT_ENTRY: _FakeEntry(good)}),
        _FakeRow("S2"),
        _FakeRow("S3", {session_summary.DEFAULT_ENTRY: _FakeEntry(bad)}),
    ]
    root = _FakeRow("root")
    root.frameset = _FakeFrameset(sessions)

    uploaded = {}

    class _CapturingFile:
        def __init__(self, path):
            uploaded["page"] = Path(path).read_text(encoding="utf-8")

    monkeypatch.setattr(aggregate, "File", _CapturingFile)
    aggregate.aggregate_reports(root)

    assert aggregate._DEFAULT_OUTPUT_ENTRY in root.entries
    page = uploaded["page"]
    review = _review_data(page)
    assert review["header"]["n_sessions"] == 1
    assert review["header"]["n_sessions_without_summary"] == 2
    assert "S2" in page and "S3" in page


@pytest.mark.parametrize("embed_all_sessions, expected", [(False, 20), (True, 150)])
def test_aggregate_reports_embed_all_sessions(tmp_path, monkeypatch,
                                               embed_all_sessions, expected):
    sessions = []
    for i in range(30):
        samples = [{"location": "x", "original": f"v{i}-{j}", "redacted": ""}
                   for j in range(5)]
        path = tmp_path / f"s{i}.json"
        path.write_text(json.dumps(_summary(f"S{i}", [_rule(n_values=5, samples=samples)])),
                        encoding="utf-8")
        sessions.append(_FakeRow(f"S{i}", {session_summary.DEFAULT_ENTRY: _FakeEntry(path)}))
    root = _FakeRow("root")
    root.frameset = _FakeFrameset(sessions)
    uploaded = {}

    class _CapturingFile:
        def __init__(self, path):
            uploaded["page"] = Path(path).read_text(encoding="utf-8")

    monkeypatch.setattr(aggregate, "File", _CapturingFile)
    aggregate.aggregate_reports(root, embed_all_sessions=embed_all_sessions)
    assert len(re.findall(r'<td class="session">', uploaded["page"])) == expected


def test_aggregate_reports_accepts_legacy_report_entry_name(tmp_path, monkeypatch):
    # Command definitions built from the old signature always pass it.
    root = _FakeRow("root")
    root.frameset = _FakeFrameset([_FakeRow("S1")])
    monkeypatch.setattr(aggregate, "File", lambda path: None)
    aggregate.aggregate_reports(
        root, report_entry_name="deidentification_report@deidentified")
    assert aggregate._DEFAULT_OUTPUT_ENTRY in root.entries
