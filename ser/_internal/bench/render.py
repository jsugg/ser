"""Markdown rendering of a report: a pure function of the parsed ``report.json``.

The layout is fixed in ADR 0003, decision 6, and pinned by a golden file. It uses only
values present in the report, never recomputes one, writes a null as ``—``, and ends
with one LF.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from ser._internal.bench.contracts import (
    DatasetResult,
    Interval,
    Report,
    ReportDataset,
    ReportLanguage,
    ReportModel,
)

_NULL: Final = "—"
_RESULT_ORDER: Final = ("model", "fast@16k", "fast@native", "chance", "majority")


def render_markdown(report: Report) -> str:
    """The report as Markdown, LF line endings, no trailing spaces.

    Three contexts, nothing else:

    - ``audit.text`` is written verbatim, unescaped, inside a fenced ```` ```text ````
      block; the report schema admits no backtick in it, so it cannot close the fence;
    - an inline code span holds only a SHA-256 digest, a commit or a
      ``public_label_set_id``, written raw: their schema patterns admit no backtick,
      backslash, ``|`` or control character, and a null there renders as ``—``;
    - every other string from the report is plain text passed through ``escape_cell``.

    The ``### fast@16k on the reference labels`` table of ``## Acceptance`` appears only
    when some language has ``comparator_datasets``; every other heading always appears,
    and an empty list renders as ``—``.
    """
    blocks = [_header(report), _configurations(report), _audit(report), *_acceptance(report)]
    blocks.append("## Languages")
    for language in report["languages"]:
        blocks.extend(_language(language))
    blocks.append("## Datasets")
    for dataset in report["datasets"]:
        blocks.extend(_dataset(dataset))
    return "\n\n".join(blocks) + "\n"


def escape_cell(text: str) -> str:
    r"""``text`` safe as plain text inside a table cell or a list item; never in a code span,
    where a backslash escapes nothing.

    ``\`` becomes ``\\``, ``|`` becomes ``\|``, a backtick becomes ``\` ``, and every
    control character (U+0000 to U+001F, U+007F) becomes ``\uXXXX`` with four
    lowercase hex digits; nothing else changes. ``escape_cell("a|b") == "a\\|b"``.
    """
    return "".join(_ESCAPES.get(c) or (f"\\u{ord(c):04x}" if _control(c) else c) for c in text)


_ESCAPES: Final = {"\\": "\\\\", "|": "\\|", "`": "\\`"}


def _control(c: str) -> bool:
    return ord(c) < 0x20 or ord(c) == 0x7F


def _text(value: object) -> str:
    """A plain-text value: ``—`` for null, ``yes``/``no`` for a boolean."""
    if value is None:
        return _NULL
    if isinstance(value, bool):
        return "yes" if value else "no"
    return escape_cell(str(value))


def _code(value: str | None) -> str:
    return f"`{_NULL if value is None else value}`"


def _list(values: Sequence[object]) -> str:
    return ", ".join(_text(v) for v in values) if values else _NULL


def _interval(value: Interval | None) -> str:
    return _NULL if value is None else f"[{_text(value['lower'])}, {_text(value['upper'])}]"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [_row(header), "|" + "---|" * len(header)]
    lines.extend(_row(r) for r in rows)
    return "\n".join(lines)


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _bullets(items: Iterable[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _model(model: ReportModel) -> str:
    return (
        f"{_text(model['model_id'])}, artifact {_code(model['artifact_sha256'])}, "
        f"profile {_text(model['profile'])}, label set {_text(model['label_set_id'])}, "
        f"public label set {_code(model['public_label_set_id'])}, "
        f"provenance {_text(model['provenance'])}, "
        f"distribution {_text(model['distribution'])}, card {_code(model['card_sha256'])}, "
        f"inventory {_code(model['training_inventory_sha256'])}"
    )


def _header(report: Report) -> str:
    protocol, bundle, code = report["protocol"], report["bundle"], report["code"]
    items = [
        f"protocol: {_text(protocol['id'])} version {_text(protocol['version'])}, "
        f"document {_code(protocol['document_sha256'])}",
        f"bundle manifest: {_code(bundle['manifest_sha256'])}",
        f"split ledger: {_code(bundle['split_ledger_sha256'])}",
        f"identity ledger: {_code(bundle['identity_ledger_sha256'])}",
        f"code: commit {_code(code['commit'])}, clean tree {_text(code['clean_tree'])}, "
        f"ser {_text(code['ser_version'])}, numpy {_text(code['numpy_version'])}, "
        f"python {_text(code['python_version'])}",
        f"model: {_model(report['model'])}",
        f"comparator: {_model(report['comparator'])}",
        f"replay manifest: {_code(report['replay_manifest_sha256'])}",
    ]
    return f"# SER benchmark report: {_text(bundle['id'])}\n\n{_bullets(items)}"


def _configurations(report: Report) -> str:
    rows = [
        (
            _text(c["id"]),
            _code(c["artifact_sha256"]),
            _text(c["input_rate"]),
            _list(c["sample_rates_fed_hz"]),
            _code(c["code_revision"]),
            _code(c["predictions_sha256"]),
            _list(c["flags"]),
        )
        for c in report["configurations"]
    ]
    header = (
        "configuration",
        "artifact",
        "input rate",
        "rates fed (Hz)",
        "code revision",
        "predictions",
        "flags",
    )
    return "## Configurations\n\n" + _table(header, rows)


def _audit(report: Report) -> str:
    return f"## Leakage audit\n\n```text\n{report['audit']['text']}```"


def _acceptance(report: Report) -> list[str]:
    acceptance = report["acceptance"]
    own = acceptance["portuguese_own_recordings"]
    items = [
        f"accepted: {_text(acceptance['accepted'])}",
        f"selection plan: {_code(acceptance['selection_plan_sha256'])}",
        f"comparator frozen: {_text(acceptance['comparator_frozen'])}",
        f"label set is the reference set: {_text(acceptance['label_set_is_reference'])}",
        f"Portuguese own recordings: {_text(own['status'])}, turns {_text(own['turns'])}",
    ]
    header = (
        "language",
        "UAR",
        "chance",
        "fast@16k UAR",
        "ECE",
        "failed rows",
        "own turns",
        "UAR ≥ 2·chance",
        "UAR ≥ fast + 0.10",
        "ECE ≤ 0.10",
        "no failed rows",
        "own ≥ 100",
        "model flags",
    )
    rows = []
    for x in acceptance["languages"]:
        conditions = x["conditions"]
        rows.append(
            (
                _text(x["language"]),
                _text(x["uar"]),
                _text(x["chance"]),
                _text(x["comparator_uar"]),
                _text(x["ece"]),
                _text(x["n_failed"]),
                _text(x["own_recordings_turns"]),
                _text(conditions["uar_vs_chance"]),
                _text(conditions["uar_vs_comparator"]),
                _text(conditions["ece"]),
                _text(conditions["no_failed_rows"]),
                _text(conditions["own_recordings"]),
                _list(x["model_flags_on_required"]),
            )
        )
    blocks = ["## Acceptance", _bullets(items), _table(header, rows)]
    comparator_rows = [
        (_text(x["language"]), _text(d["dataset"]), _list(d["scored_labels"]), _text(d["uar"]))
        for x in acceptance["languages"]
        for d in x["comparator_datasets"]
    ]
    if comparator_rows:
        blocks.append("### fast@16k on the reference labels")
        blocks.append(_table(("language", "dataset", "scored labels", "UAR"), comparator_rows))
    return blocks


def _ordered[T](results: Mapping[str, T]) -> list[tuple[str, T]]:
    return [(name, results[name]) for name in _RESULT_ORDER if name in results]


def _language(language: ReportLanguage) -> list[str]:
    items = [
        f"required datasets: {_list(language['required_datasets'])}",
        f"chance: {_text(language['chance'])}",
        f"flags: {_list(language['flags'])}",
    ]
    header = (
        "result",
        "UAR",
        "UAR 95% CI",
        "macro-F1",
        "macro-F1 95% CI",
        "ECE",
        "ECE 95% CI",
        "rows",
        "failed",
        "coverage",
        "flags",
    )
    rows = [
        (
            _text(name),
            _text(r["uar"]),
            _interval(r["intervals"]["uar"]),
            _text(r["macro_f1"]),
            _interval(r["intervals"]["macro_f1"]),
            _text(r["ece"]),
            _interval(r["intervals"]["ece"]),
            _text(r["n_rows"]),
            _text(r["n_failed"]),
            _text(r["coverage"]),
            _list(r["flags"]),
        )
        for name, r in _ordered(language["results"])
    ]
    return [f"### {_text(language['language'])}", _bullets(items), _table(header, rows)]


def _dataset(dataset: ReportDataset) -> list[str]:
    name = _text(dataset["id"])
    items = [
        f"language {_text(dataset['language'])}, role {_text(dataset['role'])}, "
        f"label set {_text(dataset['label_set_id'])}",
        f"resampling unit {_text(dataset['resampling_unit'])}, "
        f"units {_text(dataset['n_units'])}, speakers {_text(dataset['n_speakers'])}",
        f"reference labels: {_list(dataset['reference_labels'])}",
        f"reference labels without test rows: {_list(dataset['labels_without_test_rows'])}",
        f"flags: {_list(dataset['flags'])}",
    ]
    header = (
        "result",
        "scored labels",
        "UAR",
        "UAR 95% CI",
        "macro-F1",
        "macro-F1 95% CI",
        "accuracy",
        "ECE",
        "ECE 95% CI",
        "rows",
        "failed",
        "coverage",
        "out-of-set mass",
        "label not in model",
        "flags",
    )
    results = _ordered(dataset["results"])
    rows = [
        (
            _text(result),
            _list(r["scored_labels"]),
            _text(r["uar"]),
            _interval(r["intervals"]["uar"]),
            _text(r["macro_f1"]),
            _interval(r["intervals"]["macro_f1"]),
            _text(r["accuracy"]),
            _text(r["ece"]),
            _interval(r["intervals"]["ece"]),
            _text(r["n_rows"]),
            _text(r["n_failed"]),
            _text(r["coverage"]),
            _text(r["mean_out_of_set_mass"]),
            _text(r["rows_label_not_in_model"]),
            _list(r["flags"]),
        )
        for result, r in results
    ]
    blocks = [f"### {name}", _bullets(items), _table(header, rows)]
    for result, r in results:
        blocks.append(f"#### {name} · {_text(result)}")
        blocks.extend(_detail(r))
    return blocks


def _detail(result: DatasetResult) -> list[str]:
    blocks = []
    if result["per_class"]:
        rows = [
            tuple(_text(c[key]) for key in ("label", "support", "recall", "precision", "f1"))
            for c in result["per_class"]
        ]
        blocks.append(_table(("label", "support", "recall", "precision", "F1"), rows))
    confusion = result["confusion"]
    if confusion is not None:
        header = ("true \\ predicted", *(_text(c) for c in confusion["columns"]))
        rows = [(_text(r["label"]), *(_text(n) for n in r["counts"])) for r in confusion["rows"]]
        blocks.append(_table(header, rows))
    bins = result["ece_bins"]
    if bins is not None:
        rows = [
            (
                _text(b["bin"]),
                f"[{_text(b['lower'])}, {_text(b['upper'])}{']' if i == len(bins) - 1 else ')'}",
                _text(b["count"]),
                _text(b["accuracy"]),
                _text(b["confidence"]),
            )
            for i, b in enumerate(bins)
        ]
        blocks.append(_table(("bin", "range", "count", "accuracy", "confidence"), rows))
    return blocks


__all__ = ["escape_cell", "render_markdown"]
