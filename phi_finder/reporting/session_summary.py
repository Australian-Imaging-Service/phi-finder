"""Machine-readable summary of one session's de-identification.

The HTML report is for a person reading one session; this summary is what the
project-level aggregate is built from. A project can hold hundreds of thousands
of sessions, so the aggregate cannot list every changed value: review decisions
are made per *rule* instead, i.e. per field, per engine and per kind of change,
which is the same handful of rules in every session. Each session's summary
lists the rules that fired in it, with how many distinct values each changed
and a bounded sample of them as evidence.

The summary is also what a later pipeline checks a session against before
overwriting its original files: a session is only overwritten when every rule
in its summary was accepted. It therefore lists every rule the session
contains, and carries the run id and settings so decisions cannot silently be
applied to the output of a different run.

The samples reproduce original values, so the summary contains PHI and must be
handled like the HTML report.
"""

import json
import random
import tempfile
from datetime import datetime
from pathlib import Path

from fileformats.generic import File
from frametree.core.entry import DataEntry
from frametree.core.row import DataRow


SCHEMA_VERSION = 1
# Most sample values kept per rule per session.
MAX_SAMPLES_PER_RULE = 20
# Resource path the summary is attached under, next to the HTML report.
DEFAULT_ENTRY = "deidentification_summary@deidentified"
_FILENAME = "deidentification_summary.json"

ACTION_REMOVED = "removed"    # the element is gone from the file
ACTION_EMPTIED = "emptied"    # kept, but left with no value
ACTION_REPLACED = "replaced"  # kept, with a different value


def _action(diff: dict) -> str:
    """Says what kind of change a value diff is (one of the ``ACTION_*``)."""
    if diff.get("removed"):
        return ACTION_REMOVED
    if not diff.get("redacted"):
        return ACTION_EMPTIED
    return ACTION_REPLACED


def rule_key(diff: dict) -> str:
    """Returns the identity of the rule a value diff falls under.

    A rule is a field (its tag path, without sequence item indices), the engine
    that changed it, and the kind of change. The key is a plain string so it can
    be used as-is in the decisions file.

    Parameters
    ----------
    diff : dict
        A diff as produced by ``html_report.collect_value_diffs``. Diffs built
        without a ``"rule_path"`` fall back to their tag.

    Returns
    -------
    str
        ``"<rule_path>|<source>|<action>"``, e.g.
        ``"(0010,0010)|ps3.15|removed"``.
    """
    path = diff.get("rule_path") or diff.get("tag") or diff.get("name", "")
    return f"{path}|{diff.get('source', '')}|{_action(diff)}"


def build_session_summary(value_diffs: "list[dict]",
                          n_images: int,
                          session_id: str,
                          use_case: "str | None" = None,
                          run_settings: "dict | None" = None,
                          generated_at: "datetime | None" = None,
                          max_samples: int = MAX_SAMPLES_PER_RULE) -> dict:
    """Groups a session's value diffs into rules.

    Parameters
    ----------
    value_diffs : list of dict
        The session's de-duplicated diffs, as produced by
        ``html_report.collect_value_diffs``.
    n_images : int
        Number of images processed in the session.
    session_id : str
        The session's id. Also seeds the sampling, so rebuilding a summary
        from the same diffs picks the same samples.
    use_case : str, optional
        The de-identification use case applied.
    run_settings : dict, optional
        The run's version, id and settings, as passed to
        ``html_report.build_html_report``.
    generated_at : datetime.datetime, optional
        Timestamp recorded in the summary. Defaults to ``datetime.now()``.
    max_samples : int, optional
        Most sample values kept per rule. Defaults to ``MAX_SAMPLES_PER_RULE``.

    Returns
    -------
    dict
        A JSON-serialisable summary: session metadata, and under ``"rules"``
        one entry per rule, sorted by key, each with ``"key"``,
        ``"rule_path"``, ``"field"``, ``"location"``, ``"source"``,
        ``"action"``, ``"private"``, ``"free_text"``, ``"n_values"`` (distinct
        values changed in this session) and ``"samples"`` (up to
        ``max_samples`` ``{"location", "original", "redacted"}`` dicts, in the
        order they were met).
    """
    if generated_at is None:
        generated_at = datetime.now()

    grouped: "dict[str, list[dict]]" = {}
    for diff in value_diffs:
        grouped.setdefault(rule_key(diff), []).append(diff)

    rng = random.Random(session_id)
    rules = []
    for key in sorted(grouped):
        diffs = grouped[key]
        first = diffs[0]
        picked = diffs
        if len(diffs) > max_samples:
            indices = sorted(rng.sample(range(len(diffs)), max_samples))
            picked = [diffs[i] for i in indices]
        rules.append({
            "key": key,
            "rule_path": first.get("rule_path") or first.get("tag", ""),
            "field": first.get("name", ""),
            "location": first.get("rule_location") or first.get("name", ""),
            "source": first.get("source", ""),
            "action": _action(first),
            "private": bool(first.get("private")),
            "free_text": any(d.get("note") for d in diffs),
            "n_values": len(diffs),
            "samples": [
                {
                    "location": d.get("location") or d.get("name", ""),
                    "original": d.get("original", ""),
                    "redacted": d.get("redacted", ""),
                }
                for d in picked
            ],
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "run_id": (run_settings or {}).get("run_id"),
        "generated_at": generated_at.isoformat(timespec="seconds"),
        "use_case": use_case,
        "n_images": n_images,
        "run_settings": dict(run_settings or {}),
        "rules": rules,
    }


def save_session_summary(data_row: DataRow,
                         summary: dict,
                         entry_name: str = DEFAULT_ENTRY) -> DataEntry:
    """Uploads a session summary to a data row, overwriting any earlier one.

    Parameters
    ----------
    data_row : DataRow
        The session row to attach the summary to.
    summary : dict
        The summary, as produced by ``build_session_summary``.
    entry_name : str, optional
        Resource path of the summary entry. Defaults to ``DEFAULT_ENTRY``.

    Returns
    -------
    DataEntry
        The created (or re-used) entry holding the uploaded summary.
    """
    with tempfile.TemporaryDirectory(prefix="phi-finder-summary-") as tmp_dir:
        path = Path(tmp_dir) / _FILENAME
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                        encoding="utf-8")

        names = [k[0] if isinstance(k, tuple) else k
                 for k in data_row.entries_dict.keys()]
        if entry_name in names:
            entry = data_row.entry(entry_name)
        else:
            entry = data_row.create_entry(entry_name, datatype=File)
        # Assignment uploads the file while the temp dir is still alive.
        entry.item = File(path)
    return entry
