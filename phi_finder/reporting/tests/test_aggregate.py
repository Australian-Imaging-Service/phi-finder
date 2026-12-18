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


@pytest.mark.parametrize("max_samples_per_rule, expected",
                         [(None, 20), (7, 7), (0, 150), (-1, 150)])
def test_aggregate_reports_max_samples_per_rule(tmp_path, monkeypatch,
                                                max_samples_per_rule, expected):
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
    kwargs = {} if max_samples_per_rule is None else {
        "max_samples_per_rule": max_samples_per_rule}
    aggregate.aggregate_reports(root, **kwargs)
    assert len(re.findall(r'<td class="session">', uploaded["page"])) == expected


_NOTE = "CT BRAIN. Patient John Smith, seen at Westmead on 3 May 2024. No bleed."
_REDACTED = "CT BRAIN. Patient XXXX seen at XXXX on XXXX No bleed."


def _note_rule(samples=None, n_values=1):
    return _rule(
        "(0040,A160)|ner|replaced", n_values=n_values, free_text=True,
        samples=samples if samples is not None else [
            {"location": "Text Value", "original": _NOTE, "redacted": _REDACTED}])


def test_note_changes_finds_each_redaction():
    changes = aggregate.note_changes(_NOTE, _REDACTED)
    olds = [_NOTE[slice(*c["original_span"])] for c in changes]
    news = [_REDACTED[slice(*c["redacted_span"])] for c in changes]
    assert olds == ["John Smith,", "Westmead", "3 May 2024."]
    assert news == ["XXXX", "XXXX", "XXXX"]


@pytest.mark.parametrize("decisions, expected", [
    (["accepted"] * 3, _REDACTED),
    (["rejected"] * 3, _NOTE),
    (["accepted", "rejected", "accepted"],
     "CT BRAIN. Patient XXXX seen at Westmead on XXXX No bleed."),
])
def test_apply_note_decisions_restores_rejected_changes(decisions, expected):
    assert aggregate.apply_note_decisions(_NOTE, _REDACTED, decisions) == expected


@pytest.mark.parametrize("decisions", [["accepted"] * 2, ["accepted", "unreviewed", "accepted"]])
def test_apply_note_decisions_refuses_incomplete_decisions(decisions):
    with pytest.raises(ValueError):
        aggregate.apply_note_decisions(_NOTE, _REDACTED, decisions)


def test_note_digest_is_keyed_by_run():
    assert aggregate.note_digest(_NOTE, _REDACTED, "r1") \
        == aggregate.note_digest(_NOTE, _REDACTED, "r1")
    assert aggregate.note_digest(_NOTE, _REDACTED, "r1") \
        != aggregate.note_digest(_NOTE, _REDACTED, "r2")


def test_render_lets_each_note_change_be_decided():
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [_rule(), _note_rule()], run_id="run1"))
    page = aggregate.render_aggregate_html(project.result(), aggregate_id="a")
    review = _review_data(page)
    rules = {r["key"]: r for r in review["rules"]}
    index = [r["key"] for r in review["rules"]].index("(0040,A160)|ner|replaced")

    # The note rule has clickable changes instead of a Yes/No choice...
    assert f'name="d{index}"' not in page
    assert page.count(f'class="chg" role="button" tabindex="0" aria-pressed="false" '
                      f'data-rule="{index}"') == 3
    assert f'data-bulk="accepted" data-rule="{index}"' in page
    # ...while the other rule keeps its own.
    assert 'value="accepted"' in page

    note_rule = rules["(0040,A160)|ner|replaced"]
    assert note_rule["n_values_shown"] == 1
    [note] = note_rule["notes"]
    assert note["session_id"] == "S1"
    assert note["location"] == "Text Value"
    assert note["digest"] == aggregate.note_digest(_NOTE, _REDACTED, "run1")
    assert note["changes"] == aggregate.note_changes(_NOTE, _REDACTED)
    assert "notes" not in rules["(0010,0010)|ps3.15|removed"]
    # The export still carries no PHI.
    assert "Smith" not in json.dumps(review)
    assert "Westmead" not in json.dumps(review)


def test_render_warns_when_not_every_note_is_shown():
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [_note_rule(n_values=3)]))
    page = aggregate.render_aggregate_html(project.result(), aggregate_id="a")
    assert "Only 1 of 3 values are shown" in page


def test_render_escapes_note_changes():
    samples = [{"location": "x", "original": "Seen by <b>Dr Who</b> today, fine.",
                "redacted": "Seen by XXXX today, fine."}]
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [_note_rule(samples=samples)]))
    page = aggregate.render_aggregate_html(project.result(), aggregate_id="a")
    assert "<b>Dr" not in page
    assert "<del>&lt;b&gt;Dr Who&lt;/b&gt;</del><ins>XXXX</ins>" in page


def test_long_ps315_replacement_is_decided_as_a_whole():
    uid = "1.2.826.0.1.3680043.8.498.35939304416003656006618747446767853539"
    samples = [{"location": "Study Instance UID", "original": uid,
                "redacted": uid.replace("359", "416")}]
    rule = _rule("(0020,000D)|ps3.15|replaced", free_text=True, samples=samples)
    assert not aggregate.per_change_rule(rule)
    project = aggregate.ProjectAggregate()
    project.add(_summary("S1", [rule]))
    page = aggregate.render_aggregate_html(project.result(), aggregate_id="a")
    assert 'class="chg" role' not in page
    assert "decided <em>change by change</em>" not in page
    assert 'name="d0" value="accepted"' in page
    assert "notes" not in _review_data(page)["rules"][0]
