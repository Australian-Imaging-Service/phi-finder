"""Project-level de-identification review, built from the session summaries.

A project can hold hundreds of thousands of sessions, far too many changed
values for anyone to read. The aggregate therefore merges each session's
machine-readable summary (see ``phi_finder.reporting.session_summary``) into
one row per *rule* -- a field, the engine that changed it and the kind of
change -- with how many sessions and values it touched and a random sample of
up to ``MAX_SAMPLES_PER_RULE`` before/after values drawn from across the
project as evidence.

The aggregate is the single place review decisions are made. Each rule row has
an Accept Yes/No choice; the page exports the decisions as a JSON file, which a
later pipeline uses to overwrite original files: a session is only overwritten
when every rule in its own summary was accepted. The export lists every rule
with its decision (accepted, rejected or unreviewed) and carries a digest of
the session runs reviewed, so decisions cannot silently be applied to the
output of a different run. It holds no sample values, so no PHI.

Rules that rewrite free text in place (clinical notes, where the NER models
replaced each piece of personal information with ``XXXX``) are decided per
*change* instead (see ``per_change_rule``): every redaction in every note
shown is accepted or rejected on its own. Their export lists, per note, each
change's decision, its character spans and a keyed digest of the note (see
``note_digest``), never the text. When overwriting, ``apply_note_decisions``
rebuilds a note with its rejected changes restored to the original text; a
note that was not shown, or has an unreviewed change, holds back its session.

The page itself shows the samples, which reproduce original values, so the
aggregate must be handled like the per-session reports.
"""

import difflib
import hashlib
import heapq
import hmac
import html
import json
import random
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from fileformats.generic import File
from frametree.core.row import DataRow

from phi_finder.dicom_tools import html_report
from phi_finder.reporting import session_summary


_DEFAULT_FILENAME = "aggregated_report.html"
# Resource path the dataset-level aggregated report is written back under.
_DEFAULT_OUTPUT_ENTRY = "aggregated_deidentification_report@deidentified"

# 2: rules decided per change carry "notes" and the decision "per_change".
DECISIONS_SCHEMA_VERSION = 2
DECISION_ACCEPTED = "accepted"
DECISION_REJECTED = "rejected"
# Most sample values shown per rule, drawn from across the whole project.
MAX_SAMPLES_PER_RULE = 20
# Most session ids listed by name in the page in any one list (e.g. sessions
# with no summary); the rest are counted.
_MAX_LISTED_SESSIONS = 200

_ACTION_LABELS = {
    session_summary.ACTION_REMOVED: "removed",
    session_summary.ACTION_EMPTIED: "emptied",
    session_summary.ACTION_REPLACED: "replaced",
}
# Order rules are listed in, by source: the NER model's changes first, since
# they are the ones that need a person's judgement.
_SOURCE_ORDER = {"ner": 0, "ps3.15": 1}
# Word and whitespace tokens: diffs are word-level yet rebuild the exact text.
_TOKEN_RE = re.compile(r"\S+|\s+")


def per_change_rule(rule: dict) -> bool:
    """Says whether a rule is reviewed change by change rather than as a whole.

    That is a rule that rewrote free text in place, such as a clinical note in
    which each piece of personal information was replaced by ``XXXX``: one
    note can hold both right and wrong redactions, so each is decided on its
    own. A rule whose values were removed or emptied leaves nothing to pick
    from, and is decided as a whole.
    """
    return (bool(rule.get("free_text"))
            and rule.get("action") == session_summary.ACTION_REPLACED)


def note_changes(original: str, redacted: str) -> "list[dict]":
    """Splits a redacted text into its individual changes.

    The texts are compared word by word, as in the report; each run of words
    that differs is one change, typically one redacted name, date or place.

    Parameters
    ----------
    original : str
        The text before redaction.
    redacted : str
        The text after redaction.

    Returns
    -------
    list of dict
        One ``{"original_span": [start, end], "redacted_span": [start, end]}``
        per change, in text order: the character range the change covers in
        each text. The text between changes is the same in both.
    """
    orig_tokens = _TOKEN_RE.findall(original)
    redr_tokens = _TOKEN_RE.findall(redacted)
    orig_offsets = [0]
    for token in orig_tokens:
        orig_offsets.append(orig_offsets[-1] + len(token))
    redr_offsets = [0]
    for token in redr_tokens:
        redr_offsets.append(redr_offsets[-1] + len(token))
    matcher = difflib.SequenceMatcher(a=orig_tokens, b=redr_tokens, autojunk=False)
    return [
        {"original_span": [orig_offsets[i1], orig_offsets[i2]],
         "redacted_span": [redr_offsets[j1], redr_offsets[j2]]}
        for op, i1, i2, j1, j2 in matcher.get_opcodes() if op != "equal"
    ]


def apply_note_decisions(original: str, redacted: str,
                         decisions: "list[str]") -> str:
    """Rebuilds a redacted text keeping only its accepted changes.

    Parameters
    ----------
    original : str
        The text before redaction.
    redacted : str
        The text after redaction.
    decisions : list of str
        ``DECISION_ACCEPTED`` or ``DECISION_REJECTED`` for each change of
        ``note_changes(original, redacted)``, in order.

    Returns
    -------
    str
        ``redacted`` with every rejected change restored to the original text.

    Raises
    ------
    ValueError
        If there is not exactly one decision per change, or a decision is
        neither accepted nor rejected.
    """
    changes = note_changes(original, redacted)
    if len(decisions) != len(changes):
        raise ValueError(f"{len(changes)} change(s) but {len(decisions)} decision(s)")
    parts = []
    position = 0
    for change, decision in zip(changes, decisions):
        orig_start, orig_end = change["original_span"]
        redr_start, redr_end = change["redacted_span"]
        # Up to the change, the two texts agree.
        parts.append(redacted[position:redr_start])
        if decision == DECISION_ACCEPTED:
            parts.append(redacted[redr_start:redr_end])
        elif decision == DECISION_REJECTED:
            parts.append(original[orig_start:orig_end])
        else:
            raise ValueError(f"Undecided change: {decision!r}")
        position = redr_end
    parts.append(redacted[position:])
    return "".join(parts)


def note_digest(original: str, redacted: str, run_id: str) -> str:
    """Identifies a note in the exported decisions without revealing it.

    An HMAC-SHA256 of the note before and after redaction, keyed with the
    run id of the session it came from. The decisions file does not hold run
    ids, so the digest of a short value cannot be matched against guessed
    values from that file alone; the overwrite pipeline reads the run id from
    the session's summary and recomputes it.
    """
    message = json.dumps([original, redacted], ensure_ascii=False)
    return hmac.new(run_id.encode("utf-8"), message.encode("utf-8"),
                    hashlib.sha256).hexdigest()


def _entry_names(row: DataRow) -> "list[str]":
    """Returns the resource-path names of a row's entries.

    ``entries_dict`` is keyed by ``(name, order_key)`` tuples; this collapses
    those to just the names so callers can test membership by resource path.
    """
    return [k[0] if isinstance(k, tuple) else k for k in row.entries_dict.keys()]


class ProjectAggregate:
    """Merges session summaries into project-wide rules, one session at a time.

    Memory grows with the number of distinct rules and run configurations, not
    with the number of sessions, so a project of any size can be streamed
    through it. The samples kept per rule are a weighted random sample over all
    the project's changed values: each session's own samples stand in for all
    ``n_values`` values of that rule in that session, so a session that changed
    many values is represented in proportion.

    With ``max_samples=None`` nothing is sampled away: every sample of every
    session is kept, in the order the sessions were added. Memory then grows
    with the number of sessions, so this is meant for small projects.

    Parameters
    ----------
    max_samples : int or None, optional
        Most samples kept per rule. Defaults to ``MAX_SAMPLES_PER_RULE``.
        ``None`` keeps every session's samples.
    seed : int or str, optional
        Seeds the sampling, so the same summaries in the same order give the
        same samples.
    """

    def __init__(self, max_samples: "int | None" = MAX_SAMPLES_PER_RULE,
                 seed=0):
        self.max_samples = max_samples
        self._rng = random.Random(seed)
        self._rules: "dict[str, dict]" = {}
        # Per rule, a min-heap of (sampling key, tie-breaker, sample).
        self._heaps: "dict[str, list]" = {}
        self._configurations: "dict[str, dict]" = {}
        self._runs: "list[tuple[str, str]]" = []
        self._counter = 0
        self.n_sessions = 0
        self.n_images = 0
        self.n_sessions_without_changes = 0
        self.sessions_without_summary: "list[str]" = []
        self.n_sessions_without_summary = 0

    def add_missing(self, session_id: str) -> None:
        """Records a session that has no summary (not run, failed, or older)."""
        self.n_sessions_without_summary += 1
        if len(self.sessions_without_summary) < _MAX_LISTED_SESSIONS:
            self.sessions_without_summary.append(session_id)

    def add(self, summary: dict) -> None:
        """Merges one session's summary.

        Parameters
        ----------
        summary : dict
            A summary as produced by ``session_summary.build_session_summary``.
        """
        session_id = str(summary.get("session_id", ""))
        self.n_sessions += 1
        self.n_images += int(summary.get("n_images") or 0)
        run_id = str(summary.get("run_id") or "")
        self._runs.append((session_id, run_id))
        self._add_configuration(summary)
        rules = summary.get("rules") or []
        if not rules:
            self.n_sessions_without_changes += 1
        for rule in rules:
            self._add_rule(session_id, run_id, rule)

    def _add_configuration(self, summary: dict) -> None:
        settings = {
            k: v for k, v in (summary.get("run_settings") or {}).items()
            if k != "run_id"
        }
        settings = {"use_case": summary.get("use_case"), **settings}
        key = json.dumps(settings, sort_keys=True, default=str)
        config = self._configurations.setdefault(
            key, {"settings": settings, "n_sessions": 0})
        config["n_sessions"] += 1

    def _add_rule(self, session_id: str, run_id: str, rule: dict) -> None:
        key = rule["key"]
        merged = self._rules.get(key)
        if merged is None:
            merged = self._rules[key] = {
                "key": key,
                "rule_path": rule.get("rule_path", ""),
                "field": rule.get("field", ""),
                "location": rule.get("location", ""),
                "source": rule.get("source", ""),
                "action": rule.get("action", ""),
                "private": bool(rule.get("private")),
                "free_text": False,
                "n_sessions": 0,
                "n_values": 0,
            }
            self._heaps[key] = []
        n_values = int(rule.get("n_values") or 0)
        merged["n_sessions"] += 1
        merged["n_values"] += n_values
        merged["free_text"] = merged["free_text"] or bool(rule.get("free_text"))

        samples = rule.get("samples") or []
        if not samples:
            return
        # Weighted reservoir sampling (Efraimidis-Spirakis): each sample stands
        # in for n_values / len(samples) of this session's values.
        weight = max(n_values, len(samples)) / len(samples)
        heap = self._heaps[key]
        for sample in samples:
            sort_key = self._rng.random() ** (1.0 / weight)
            self._counter += 1
            item = (sort_key, self._counter,
                    {**sample, "session_id": session_id, "run_id": run_id})
            if self.max_samples is None or len(heap) < self.max_samples:
                heapq.heappush(heap, item)
            elif sort_key > heap[0][0]:
                heapq.heapreplace(heap, item)

    def sessions_digest(self) -> str:
        """Fingerprints the session runs that went into the aggregate.

        A SHA-256 over the sorted ``session_id:run_id`` pairs. Recomputing it
        from the summaries current at overwrite time tells whether any session
        was re-run, added or lost since the decisions were made.
        """
        digest = hashlib.sha256()
        for session_id, run_id in sorted(self._runs):
            digest.update(f"{session_id}:{run_id}\n".encode("utf-8"))
        return digest.hexdigest()

    def result(self) -> dict:
        """Returns the merged project data.

        Returns
        -------
        dict
            Project counts, ``"configurations"`` (each distinct set of run
            settings with how many sessions used it, most used first),
            ``"sessions_digest"``, and ``"rules"``: one entry per rule, NER
            rules first, each with its counts and up to ``max_samples``
            ``"samples"`` (``{"session_id", "run_id", "location", "original",
            "redacted"}``), in sampling order -- or, when ``max_samples`` is
            ``None``, every sample in the order the sessions were added.
            ``"all_samples"`` says which of the two it is.
        """
        keep_all = self.max_samples is None
        rules = []
        for key, rule in self._rules.items():
            if keep_all:
                # In session order: the tie-breaker counts samples as added.
                ordered = sorted(self._heaps[key], key=lambda item: item[1])
            else:
                ordered = sorted(self._heaps[key], reverse=True)
            samples = [item[2] for item in ordered]
            rules.append({**rule, "samples": samples})
        rules.sort(key=lambda r: (
            _SOURCE_ORDER.get(r["source"], 2),
            r["location"].casefold(),
            r["key"],
        ))
        configurations = sorted(
            self._configurations.values(), key=lambda c: -c["n_sessions"])
        return {
            "n_sessions": self.n_sessions,
            "n_images": self.n_images,
            "n_sessions_without_changes": self.n_sessions_without_changes,
            "n_sessions_without_summary": self.n_sessions_without_summary,
            "sessions_without_summary": list(self.sessions_without_summary),
            "sessions_digest": self.sessions_digest(),
            "all_samples": keep_all,
            "configurations": configurations,
            "rules": rules,
        }


def _esc(value: object) -> str:
    return html.escape(str(value))


def _render_value(text: str, empty_label: str) -> str:
    return _esc(text) if text else f"<em>{empty_label}</em>"


def _render_note_changes(original: str, redacted: str, index: int,
                         note: int) -> str:
    """Renders a word-level diff whose every change can be clicked.

    Each change is a toggle carrying its rule, note and change numbers, which
    the page script keys the reviewer's decision on.
    """
    parts = []
    position = 0
    for number, change in enumerate(note_changes(original, redacted)):
        orig_start, orig_end = change["original_span"]
        redr_start, redr_end = change["redacted_span"]
        parts.append(_esc(redacted[position:redr_start]))
        old = original[orig_start:orig_end]
        new = redacted[redr_start:redr_end]
        inner = (f"<del>{_esc(old)}</del>" if old else "") + \
            (f"<ins>{_esc(new)}</ins>" if new else "")
        parts.append(
            f'<span class="chg" role="button" tabindex="0" aria-pressed="false" '
            f'data-rule="{index}" data-note="{note}" data-change="{number}" '
            'title="Click to reject this change (keep the original text); '
            'click again to accept it">' + inner + "</span>"
        )
        position = redr_end
    parts.append(_esc(redacted[position:]))
    return "".join(parts)


def _render_samples(index: int, rule: dict) -> str:
    """Renders a rule's samples as a small before/after table."""
    if not rule["samples"]:
        return '<span class="muted">none kept</span>'
    per_change = per_change_rule(rule)
    rows = []
    for note, sample in enumerate(rule["samples"]):
        original = sample.get("original", "")
        redacted = sample.get("redacted", "")
        if rule["action"] == session_summary.ACTION_REMOVED:
            after = "<em>(field removed)</em>"
        else:
            after = _render_value(redacted, "(emptied)")
        if per_change:
            # Long text reads better as one word-level diff than as two blobs.
            change = (f'<td colspan="2" class="diff">'
                      f"{_render_note_changes(original, redacted, index, note)}</td>")
        else:
            change = (f'<td class="before">{_render_value(original, "(blank)")}</td>'
                      f'<td class="after">{after}</td>')
        rows.append(
            f'<tr><td class="session">{_esc(sample.get("session_id", ""))}</td>'
            f'<td class="loc">{_esc(sample.get("location", ""))}</td>{change}</tr>'
        )
    shown = len(rule["samples"])
    unshown = ""
    if per_change and shown < rule["n_values"]:
        unshown = (
            f'<p class="warning">Only {shown:,} of {rule["n_values"]:,} values '
            "are shown. Sessions whose values are not shown here cannot be "
            "overwritten.</p>")
    return (
        f"<details{' open' if per_change else ''}>"
        f"<summary>{shown} sample(s)</summary>{unshown}"
        '<table class="samples"><thead><tr><th>Session</th><th>Location</th>'
        "<th>Original</th><th>After</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table></details>"
    )


def _render_accept(index: int, rule: dict) -> str:
    """Renders a rule's decision cell: Yes/No, or per-change progress."""
    if per_change_rule(rule) and rule["samples"]:
        return (
            f'<span class="change-progress" data-rule="{index}"></span><br>'
            f'<button type="button" class="small" data-bulk="accepted" '
            f'data-rule="{index}">Accept the rest</button><br>'
            f'<button type="button" class="small" data-bulk="" '
            f'data-rule="{index}">Reset</button>'
        )
    return (
        f'<label><input type="radio" name="d{index}" value="accepted"> Yes</label> '
        f'<label><input type="radio" name="d{index}" value="rejected"> No</label>'
    )


def _note_records(rule: dict) -> "list[dict]":
    """Describes a per-change rule's notes for the export, without their text."""
    records = []
    for sample in rule["samples"]:
        original = sample.get("original", "")
        redacted = sample.get("redacted", "")
        records.append({
            "session_id": sample.get("session_id", ""),
            "location": sample.get("location", ""),
            "digest": note_digest(original, redacted, sample.get("run_id", "")),
            "changes": note_changes(original, redacted),
        })
    return records


def _render_rule_rows(rules: "list[tuple[int, dict]]") -> str:
    rows = []
    for index, rule in rules:
        field = _esc(rule["location"] or rule["field"]) or "<em>(unnamed field)</em>"
        rows.append(
            f'      <tr data-index="{index}">'
            f'<td class="field">{field}</td>'
            f'<td class="tag">{_esc(rule["rule_path"])}</td>'
            f'<td class="profile">{html_report._source_pill(rule["source"])}</td>'
            f'<td class="change">{_esc(_ACTION_LABELS.get(rule["action"], rule["action"]))}</td>'
            f'<td class="num">{rule["n_sessions"]:,}</td>'
            f'<td class="num">{rule["n_values"]:,}</td>'
            f"<td>{_render_samples(index, rule)}</td>"
            f'<td class="accept">{_render_accept(index, rule)}</td></tr>'
        )
    return "\n".join(rows)


def _rule_table(rules: "list[tuple[int, dict]]") -> str:
    return (
        '    <div class="table-wrap">\n'
        "    <table>\n"
        "      <thead><tr><th>Field</th><th>Tag path</th><th>Profile</th>"
        "<th>Change</th><th>Sessions</th><th>Values</th><th>Samples</th>"
        "<th>Accept?</th></tr></thead>\n"
        "      <tbody>\n"
        f"{_render_rule_rows(rules)}\n"
        "      </tbody>\n"
        "    </table>\n"
        "    </div>"
    )


def _render_configurations(configurations: "list[dict]") -> str:
    if not configurations:
        return ""
    keys: "list[str]" = []
    for config in configurations:
        for key in config["settings"]:
            if key not in keys:
                keys.append(key)
    labels = {"use_case": "Use case", **html_report._RUN_SETTING_LABELS}
    head = "".join(f"<th>{_esc(labels.get(k, k))}</th>" for k in keys)
    rows = "\n".join(
        "      <tr>" + "".join(
            f'<td class="setting">{_esc(config["settings"].get(k, ""))}</td>'
            for k in keys
        ) + f'<td class="num">{config["n_sessions"]:,}</td></tr>'
        for config in configurations
    )
    warning = ""
    if len(configurations) > 1:
        warning = (
            '      <p class="warning">Sessions in this project were '
            "de-identified with different versions or settings. A rule's "
            "samples may come from any of them.</p>\n"
        )
    return (
        "\n    <section>\n      <h2>Run configurations</h2>\n"
        "      <p>Each distinct phi-finder version and set of settings the "
        "sessions were de-identified with, and how many sessions used it.</p>\n"
        + warning +
        '    <div class="table-wrap">\n    <table>\n'
        f"      <thead><tr>{head}<th>Sessions</th></tr></thead>\n"
        f"      <tbody>\n{rows}\n      </tbody>\n    </table>\n    </div>\n"
        "    </section>"
    )


def _render_missing(data: dict) -> str:
    n_missing = data["n_sessions_without_summary"]
    if not n_missing:
        return ""
    listed = data["sessions_without_summary"]
    more = n_missing - len(listed)
    items = ", ".join(_esc(s) for s in listed)
    if more > 0:
        items += f" &hellip; and {more:,} more"
    return (
        "\n    <section>\n      <h2>Sessions not covered</h2>\n"
        f'      <p class="warning">{n_missing:,} session(s) have no '
        "de-identification summary: they were not processed, the run failed, "
        "or they were processed by a phi-finder version that did not write "
        "summaries. They are not part of this review and will not be "
        "overwritten until they are re-run and reviewed.</p>\n"
        f"      <details><summary>Session ids</summary><p>{items}</p></details>\n"
        "    </section>"
    )


def _export_rule(rule: dict) -> dict:
    """Returns a rule as the page embeds it for the export: no sample values."""
    exported = {k: v for k, v in rule.items() if k != "samples"}
    if per_change_rule(rule) and rule["samples"]:
        exported["n_values_shown"] = len(rule["samples"])
        exported["notes"] = _note_records(rule)
    return exported


def _script_json(value: object) -> str:
    """Serialises ``value`` for embedding in a ``<script>`` element."""
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


_CSS = """
    :root { --bg: #f4f6f8; --card: #fff; --ink: #1c2530; --muted: #67717e;
            --line: #e3e7ec; --accent: #2f5d8c; }
    * { box-sizing: border-box; }
    body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica,
           Arial, sans-serif; background: var(--bg); color: var(--ink);
           margin: 0; padding: 2rem 1rem; line-height: 1.55; }
    main { max-width: 1280px; margin: 0 auto; background: var(--card);
           border: 1px solid var(--line); border-radius: 10px;
           padding: 1.75rem 2rem 2rem; box-shadow: 0 1px 3px rgba(16,24,40,.06); }
    h1 { font-size: 1.6rem; margin: 0 0 .2rem; letter-spacing: -.01em; }
    .subtitle { margin: 0 0 1.25rem; color: var(--muted); }
    h2 { font-size: 1.15rem; margin: 0 0 .5rem; padding-bottom: .3rem;
         border-bottom: 2px solid var(--accent); display: inline-block; }
    section { margin-top: 2rem; }
    p { margin: .5rem 0 .9rem; }
    .stats { display: flex; flex-wrap: wrap; gap: .75rem; }
    .stat { flex: 1 1 8rem; background: #f8fafc; border: 1px solid var(--line);
            border-radius: 8px; padding: .55rem .8rem; }
    .stat-value { display: block; font-size: 1.2rem; font-weight: 600; }
    .stat-label { display: block; font-size: .7rem; color: var(--muted);
                  text-transform: uppercase; letter-spacing: .05em; }
    .warning { background: #fff8e6; border: 1px solid #f0dca6;
               border-left: 4px solid #d9a406; border-radius: 6px;
               padding: .6rem .9rem; font-size: .9rem; }
    .table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }
    table { border-collapse: collapse; width: 100%; font-size: .86rem; }
    th, td { text-align: left; vertical-align: top; padding: .45rem .6rem;
             border-bottom: 1px solid var(--line); overflow-wrap: anywhere; }
    thead th { background: #f8fafc; color: var(--muted); font-size: .72rem;
               text-transform: uppercase; letter-spacing: .05em; white-space: nowrap; }
    tbody tr:last-child td { border-bottom: none; }
    td.tag, td.setting, td.before, td.after, td.session, td.loc {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .8rem; }
    td.tag, td.change { color: var(--muted); white-space: nowrap; }
    td.field { min-width: 9rem; }
    td.num { text-align: right; white-space: nowrap; }
    td.before { background: #fff5f5; color: #9b2226; }
    td.after { background: #f2faf5; color: #14663a; }
    td.profile, td.accept { white-space: nowrap; }
    td em { color: var(--muted); }
    tr.accepted > td.accept { background: #eaf6ee; }
    tr.rejected > td.accept { background: #fdecec; }
    tr.partial > td.accept { background: #fff8e6; }
    table.samples { margin-top: .4rem; font-size: .8rem; min-width: 30rem; }
    td.diff { white-space: pre-wrap; }
    del { background: #ffdcdc; color: #8a1c22; }
    ins { background: #d6f5e0; color: #14663a; text-decoration: none; }
    .chg { cursor: pointer; border-radius: 3px; padding: 0 1px;
           box-shadow: 0 0 0 1px #b8bec7;
           -webkit-box-decoration-break: clone; box-decoration-break: clone; }
    .chg:hover, .chg:focus { box-shadow: 0 0 0 2px var(--accent); outline: none; }
    .chg.accepted { box-shadow: 0 0 0 2px #2e9e5b; }
    .chg.accepted del { opacity: .55; }
    .chg.rejected { box-shadow: 0 0 0 2px #c0392b; }
    .chg.rejected del { text-decoration: none; background: #fff1b8; color: var(--ink); }
    .chg.rejected ins { text-decoration: line-through; opacity: .45; }
    .legend .chg { cursor: default; }
    .change-progress { display: inline-block; min-width: 9rem; max-width: 11rem;
                       white-space: normal; font-size: .8rem; color: var(--muted); }
    .pill { display: inline-block; font-size: .7rem; font-weight: 600;
            padding: .05rem .45rem; border-radius: 999px; white-space: nowrap; }
    .pill-ps315 { background: #e9f0fa; color: #24547f; border: 1px solid #cbdcf2; }
    .pill-ner { background: #eeeffd; color: #443c9c; border: 1px solid #d5d7f6; }
    .muted { color: var(--muted); }
    summary { cursor: pointer; color: var(--accent); }
    .toolbar { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center;
               margin: .75rem 0; }
    button { font: inherit; font-size: .85rem; padding: .35rem .8rem;
             border: 1px solid var(--line); border-radius: 6px; background: #f8fafc;
             cursor: pointer; }
    button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
    button.small { font-size: .75rem; padding: .15rem .5rem; margin-top: .3rem; }
    input[type=text] { font: inherit; padding: .35rem .5rem;
                       border: 1px solid var(--line); border-radius: 6px; }
    #progress { color: var(--muted); font-size: .85rem; }
    footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--line);
             font-size: .8rem; color: var(--muted); }
"""

_SCRIPT = """
(function () {
  const data = JSON.parse(document.getElementById("review-data").textContent);
  // Per-change decisions, keyed "rule-note-change": "accepted" or "rejected".
  const changes = {};
  let unsaved = false;

  function changeKey(i, j, k) { return i + "-" + j + "-" + k; }
  function eachChange(rule, i, fn) {
    (rule.notes || []).forEach(function (note, j) {
      note.changes.forEach(function (change, k) { fn(changeKey(i, j, k), j, k); });
    });
  }
  function changeCounts(rule, i) {
    const counts = { accepted: 0, rejected: 0, unreviewed: 0 };
    eachChange(rule, i, function (key) { counts[changes[key] || "unreviewed"] += 1; });
    return counts;
  }
  function decisionOf(i) {
    const rule = data.rules[i];
    if (rule.notes) {
      return changeCounts(rule, i).unreviewed ? "unreviewed" : "per_change";
    }
    const checked = document.querySelector('input[name="d' + i + '"]:checked');
    return checked ? checked.value : "unreviewed";
  }
  function refresh() {
    let reviewed = 0;
    data.rules.forEach(function (rule, i) {
      const decision = decisionOf(i);
      const row = document.querySelector('tr[data-index="' + i + '"]');
      let rowClass = decision;
      if (rule.notes) {
        const counts = changeCounts(rule, i);
        const total = counts.accepted + counts.rejected + counts.unreviewed;
        rowClass = counts.unreviewed ? "" : counts.rejected ? "partial" : "accepted";
        row.querySelector(".change-progress").textContent =
          (total - counts.unreviewed) + " of " + total + " change(s) decided, " +
          counts.rejected + " rejected";
      }
      row.classList.toggle("accepted", rowClass === "accepted");
      row.classList.toggle("rejected", rowClass === "rejected");
      row.classList.toggle("partial", rowClass === "partial");
      if (decision !== "unreviewed") reviewed += 1;
    });
    document.querySelectorAll(".chg[data-rule]").forEach(function (el) {
      const value = changes[changeKey(el.dataset.rule, el.dataset.note, el.dataset.change)];
      el.classList.toggle("accepted", value === "accepted");
      el.classList.toggle("rejected", value === "rejected");
      el.setAttribute("aria-pressed", value === "rejected" ? "true" : "false");
    });
    document.getElementById("progress").textContent =
      reviewed + " of " + data.rules.length + " rule(s) reviewed";
  }
  // value "accepted" or "rejected" sets every change; "" clears them all;
  // onlyUnreviewed leaves changes already decided as they are.
  function setChanges(i, value, onlyUnreviewed) {
    eachChange(data.rules[i], i, function (key) {
      if (onlyUnreviewed && changes[key]) return;
      if (value) { changes[key] = value; } else { delete changes[key]; }
    });
  }
  function setAll(filter, value) {
    data.rules.forEach(function (rule, i) {
      if (!filter(rule)) return;
      if (rule.notes) { setChanges(i, value, false); return; }
      document.querySelectorAll('input[name="d' + i + '"]').forEach(function (input) {
        input.checked = input.value === value;
      });
    });
    unsaved = true;
    refresh();
  }
  // A change starts undecided; clicking rejects it, clicking again accepts it.
  function toggleChange(el) {
    const key = changeKey(el.dataset.rule, el.dataset.note, el.dataset.change);
    changes[key] = changes[key] === "rejected" ? "accepted" : "rejected";
    unsaved = true;
    refresh();
  }

  document.addEventListener("change", function (event) {
    if (event.target.name && /^d\\d+$/.test(event.target.name)) {
      unsaved = true;
      refresh();
    }
  });
  document.addEventListener("click", function (event) {
    const chg = event.target.closest(".chg[data-rule]");
    if (chg) { toggleChange(chg); return; }
    const bulk = event.target.closest("button[data-bulk]");
    if (bulk) {
      setChanges(Number(bulk.dataset.rule), bulk.dataset.bulk, bulk.dataset.bulk !== "");
      unsaved = true;
      refresh();
    }
  });
  document.addEventListener("keydown", function (event) {
    const chg = event.target.closest && event.target.closest(".chg[data-rule]");
    if (chg && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      toggleChange(chg);
    }
  });
  document.getElementById("accept-ps315").addEventListener("click", function () {
    setAll(function (rule) { return rule.source === "ps3.15"; }, "accepted");
  });
  document.getElementById("clear-all").addEventListener("click", function () {
    setAll(function () { return true; }, "");
  });
  document.getElementById("export").addEventListener("click", function () {
    const reviewer = document.getElementById("reviewer").value.trim();
    if (!reviewer) {
      alert("Enter the reviewer's name before exporting.");
      document.getElementById("reviewer").focus();
      return;
    }
    const rules = data.rules.map(function (rule, i) {
      const out = Object.assign({}, rule, { decision: decisionOf(i) });
      if (rule.notes) {
        out.change_counts = changeCounts(rule, i);
        out.notes = rule.notes.map(function (note, j) {
          return Object.assign({}, note, {
            changes: note.changes.map(function (change, k) {
              return Object.assign({}, change, {
                decision: changes[changeKey(i, j, k)] || "unreviewed"
              });
            })
          });
        });
      }
      return out;
    });
    const counts = { accepted: 0, rejected: 0, per_change: 0, unreviewed: 0 };
    rules.forEach(function (rule) { counts[rule.decision] += 1; });
    if (counts.unreviewed && !confirm(counts.unreviewed + " rule(s) have not been " +
        "fully reviewed. Sessions containing them will not be overwritten. " +
        "Export anyway?")) {
      return;
    }
    const out = Object.assign({}, data.header, {
      exported_at: new Date().toISOString(),
      reviewer: reviewer,
      decision_counts: counts,
      rules: rules
    });
    const blob = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "deidentification_decisions.json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(function () { URL.revokeObjectURL(link.href); }, 1000);
    unsaved = false;
  });
  window.addEventListener("beforeunload", function (event) {
    if (unsaved) { event.preventDefault(); event.returnValue = ""; }
  });
  refresh();
})();
"""


def render_aggregate_html(data: dict,
                          aggregate_id: str,
                          generated_at: "datetime | None" = None) -> str:
    """Renders the project review page.

    Parameters
    ----------
    data : dict
        The merged project data, as returned by ``ProjectAggregate.result``.
    aggregate_id : str
        Identifies this aggregate; carried into the exported decisions.
    generated_at : datetime.datetime, optional
        Timestamp shown in the footer and recorded in the exported decisions.
        Defaults to ``datetime.now()``.

    Returns
    -------
    str
        A self-contained HTML document (inline styles and script, no external
        assets).
    """
    if generated_at is None:
        generated_at = datetime.now()
    rules = data["rules"]
    indexed = list(enumerate(rules))
    standard = [(i, r) for i, r in indexed if not r["private"]]
    private = [(i, r) for i, r in indexed if r["private"]]

    stats = [
        (f"{data['n_sessions']:,}", "session(s) reviewed"),
        (f"{data['n_images']:,}", "image(s)"),
        (f"{len(rules):,}", "rule(s) to decide"),
        (f"{data['n_sessions_without_summary']:,}", "session(s) not covered"),
    ]
    summary = "\n".join(
        f'      <div class="stat"><span class="stat-value">{value}</span>'
        f'<span class="stat-label">{label}</span></div>'
        for value, label in stats
    )

    if data.get("all_samples"):
        samples_note = (
            "The samples come from every session in the project, up to "
            f"{session_summary.MAX_SAMPLES_PER_RULE} per rule per session.")
    else:
        samples_note = (
            "The samples are drawn at random from across the project.")

    if any(per_change_rule(r) and r["samples"] for r in rules):
        notes_help = (
            "      <p>Rules that rewrote free text, such as clinical notes, are "
            "decided <em>change by change</em> instead. Each redaction is a "
            "change: click it to <strong>reject</strong> it, which keeps the "
            "original text there, and click again to accept it. "
            "<strong>Accept the rest</strong> accepts every change of the rule "
            "not yet decided. Rejecting a change does not hold its session "
            "back: the note is overwritten with only its accepted changes. A "
            "note with an undecided change, or one not shown here, holds back "
            'its session.</p>\n      <p class="legend">'
            '<span class="chg"><del>John Smith</del><ins>XXXX</ins></span> '
            'undecided &middot; <span class="chg accepted"><del>John Smith'
            '</del><ins>XXXX</ins></span> accepted &middot; <span class="chg '
            'rejected"><del>John Smith</del><ins>XXXX</ins></span> rejected '
            "(original kept)</p>\n"
        )
    else:
        notes_help = ""
    if rules:
        tables = ""
        if standard:
            tables += "\n      <h3>Standard fields</h3>\n" + _rule_table(standard)
        if private:
            tables += (
                "\n      <h3>Private (manufacturer-defined) fields</h3>\n"
                + _rule_table(private)
            )
        review = (
            "\n    <section>\n      <h2>Rules to review</h2>\n"
            "      <p>Each row is one <em>rule</em>: a field, what de-identified "
            "it, and how it was changed, merged over every session it occurred "
            "in. <strong>Profile</strong> says what changed it: <em>PS3.15</em> "
            "is the fixed action the DICOM Basic Confidentiality Profile "
            "prescribes, the same in every session; <em>NER model</em> means "
            "phi-finder's text-recognition models read each value and removed "
            "what looked like personal information, so its samples deserve a "
            "closer look. " + samples_note + "</p>\n"
            "      <p>Mark each rule <strong>Yes</strong> to accept it or "
            "<strong>No</strong> to reject it. A session's original files will "
            "only be overwritten if <em>every</em> rule that occurs in it was "
            "accepted; a rejected or unreviewed rule holds back every session "
            "it occurs in.</p>\n"
            + notes_help +
            '      <p class="warning">The samples reproduce original values, '
            "including personal information, and must be handled "
            "accordingly.</p>\n"
            '      <div class="toolbar">'
            '<button type="button" id="accept-ps315">Accept all PS3.15 rules</button>'
            '<button type="button" id="clear-all">Clear all decisions</button>'
            '<span id="progress"></span></div>'
            + tables + "\n    </section>"
        )
    else:
        review = (
            "\n    <section>\n      <p>No session in this project had any "
            "field changed, so there is nothing to review.</p>\n    </section>"
        )

    export = (
        "\n    <section>\n      <h2>Export decisions</h2>\n"
        "      <p>Downloads the decisions as JSON: every rule with its decision "
        "(<em>accepted</em>, <em>rejected</em>, <em>unreviewed</em>, or "
        "<em>per_change</em> for a rule decided change by change, which also "
        "lists each change's decision), the reviewer, and a fingerprint of the "
        "session runs reviewed here. It contains no sample values. Decisions "
        "are not saved anywhere else: export them before closing this page."
        "</p>\n"
        '      <div class="toolbar"><label>Reviewer '
        '<input type="text" id="reviewer" autocomplete="name"></label>'
        '<button type="button" class="primary" id="export">'
        "Export decisions (JSON)</button></div>\n    </section>"
    )

    header = {
        "schema_version": DECISIONS_SCHEMA_VERSION,
        "kind": "phi-finder-deidentification-decisions",
        "aggregate_id": aggregate_id,
        "aggregate_generated_at": generated_at.isoformat(timespec="seconds"),
        "sessions_digest": data["sessions_digest"],
        "n_sessions": data["n_sessions"],
        "n_sessions_without_summary": data["n_sessions_without_summary"],
        "configurations": data["configurations"],
    }
    script_data = {
        "header": header,
        "rules": [_export_rule(rule) for rule in rules],
    }
    footer = (
        "Generated by phi-finder " + _esc(html_report.phi_finder_version())
        + " on " + _esc(generated_at.strftime("%d %B %Y at %H:%M"))
        + " &middot; aggregate " + _esc(aggregate_id)
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Project de-identification review</title>
  <style>{_CSS}  </style>
</head>
<body>
  <main>
    <h1>Project de-identification review</h1>
    <p class="subtitle">What phi-finder changed across this project, and which of it to accept</p>
    <div class="stats">
{summary}
    </div>
{_render_missing(data)}
{_render_configurations(data["configurations"])}
{review}
{export}
    <footer>{footer}</footer>
  </main>
  <script type="application/json" id="review-data">{_script_json(script_data)}</script>
  <script>{_SCRIPT}</script>
</body>
</html>
"""


def aggregate_reports(
        data_row: DataRow,
        summary_entry_name: str = session_summary.DEFAULT_ENTRY,
        output_entry_name: str = _DEFAULT_OUTPUT_ENTRY,
        embed_all_sessions: bool = False) -> None:
    """Builds the project review page from every session's summary.

    This is the pydra2app command entrypoint. It runs on the
    ``medimage/constant`` (dataset root) row and, like
    ``deidentify_dicom_files``, does its own data access through the frametree
    row API rather than declaring typed file inputs: frametree cannot serialise
    a collection-typed task field, so the fan-in over sessions is done here.

    It walks every session row, reads the summary ``deidentify_dicom_files``
    attached under ``summary_entry_name``, merges them (see
    ``ProjectAggregate``) and uploads the review page back onto the constant
    row under ``output_entry_name``. Sessions without a summary are listed as
    not covered.

    Parameters
    ----------
    data_row : DataRow
        The ``medimage/constant`` (dataset root) row the command operates on.
    summary_entry_name : str, optional
        Resource path of the per-session summary entry to read.
    output_entry_name : str, optional
        Resource path to write the review page to on the constant row.
    embed_all_sessions : bool, optional (default False)
        If True, the page shows the samples of every session instead of a
        random sample of ``MAX_SAMPLES_PER_RULE`` per rule drawn from across
        the project, so that every session can be reviewed. Meant for small
        projects. Each session's own summary still holds at most 
        ``session_summary.MAX_SAMPLES_PER_RULE`` samples per rule.

    Returns
    -------
    None : None
        The review page is uploaded to the data row; nothing is returned.
    """
    project = ProjectAggregate(
        max_samples=None if embed_all_sessions else MAX_SAMPLES_PER_RULE)
    for session in data_row.frameset.rows("session"):
        if summary_entry_name not in _entry_names(session):
            project.add_missing(session.id)
            continue
        # Assignment access (``.item``) downloads the summary file locally.
        summary_file = session.entry(summary_entry_name).item
        try:
            summary = json.loads(Path(summary_file).read_text(encoding="utf-8"))
        except ValueError:
            # An unreadable summary is as good as none: the session is not
            # reviewed, so it must not count as covered.
            project.add_missing(session.id)
            continue
        project.add(summary)

    page = render_aggregate_html(project.result(), aggregate_id=uuid.uuid4().hex)

    with tempfile.TemporaryDirectory(prefix="phi-finder-aggregate-") as tmp_dir:
        destination = Path(tmp_dir) / _DEFAULT_FILENAME
        destination.write_text(page, encoding="utf-8")

        if output_entry_name in _entry_names(data_row):
            entry = data_row.entry(output_entry_name)
        else:
            entry = data_row.create_entry(output_entry_name, datatype=File)
        # Assignment uploads the file while the temp dir is still alive.
        entry.item = File(destination)
    return None
