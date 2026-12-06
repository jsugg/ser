"""Command line of ``ser bench`` (ADR 0003, decision 4).

Exit status 0 on success, 1 when the command could not do its job (one stderr line
``ser-bench: error: <code>``, nothing on stdout), 2 when the leakage audit failed (the
audit block on stdout, nothing on stderr). argparse's own exit status 2 is never used.
"""

from __future__ import annotations

import argparse
import io
import re
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, NoReturn, TextIO

from ser._internal.bench.designation import GitRepository, PlanRef, parse_plan_ref
from ser._internal.bench.errors import BenchError, BenchUsageError

USAGE: Final = (
    "usage: ser bench audit --bundle DIR\n"
    "       ser bench run --bundle DIR --model CARD [--comparator CARD]"
    " [--selection-plan COMMIT:PATH] [--own-recordings FILE] [--native-archive FILE]"
    " [--attempt ID] --out DIR\n"
    "       ser bench eval-policy --bundle DIR --model PATH --out DIR [--split {test,dev}] [--force]\n"
    "       ser bench replay --bundle DIR --run DIR --out DIR\n"
    "       ser bench compare --bundle DIR --run-a DIR --run-b DIR"
    " --basis {reference,common} --run-log COMMIT:PATH --out DIR\n"
    "       ser bench select --bundle DIR --plan COMMIT:PATH --cost-evidence FILE"
    " --run-log COMMIT:PATH --run DIR [--run DIR ...] --out DIR\n"
    "       ser bench make-card --model PATH --out PATH [--profile {fast,medium,accurate}]"
    " [--inventory PATH] [--card-id ID] [--notes TEXT] [--force]\n"
)
"""Printed to stderr before a usage error line, and first by ``--help``."""

HELP: Final = USAGE + (
    "\n"
    "Without --comparator, run derives the comparator from the installed fast model, which\n"
    "must be the pinned legacy artifact. The default model file, ser_model.ser, is refused\n"
    "(comparator_invalid): put that artifact in the models folder and set\n"
    "SER_MODEL_FILE_NAME=ser_model.pkl, or pass --comparator CARD.\n"
    "A refusal is one line, ser-bench: error: <code>; docs/benchmark-harness.md lists the codes.\n"
    "make-card inspects a safe .ser artifact without loading it and writes a validated model card.\n"
    "Its profile is read from the artifact; --profile, if given, must match it (model_mismatch).\n"
)
"""Printed to stdout by ``--help`` (exit 0): the usage, then how to name the comparator."""

_ATTEMPT = re.compile(r"[0-9a-f]{32}")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise BenchUsageError(message)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        raise BenchUsageError(message or "")


class _Once(argparse.Action):
    """A flag that may be given once."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest) is not None:
            raise BenchUsageError(f"{option_string} given twice")
        setattr(namespace, self.dest, values)


class _OnceFlag(argparse.Action):
    """A no-value flag that may be given once."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest) is not None:
            raise BenchUsageError(f"{option_string} given twice")
        setattr(namespace, self.dest, True)


def _plan_ref(text: str) -> PlanRef:
    try:
        return parse_plan_ref(text)
    except ValueError:
        raise BenchUsageError("a COMMIT:PATH reference is malformed") from None


def _attempt(text: str) -> str:
    if _ATTEMPT.fullmatch(text) is None:
        raise BenchUsageError("an attempt id is 32 lowercase hexadecimal digits")
    return text


def _basis(text: str) -> str:
    if text not in ("reference", "common"):
        raise BenchUsageError("--basis is reference or common")
    return text


def _profile(text: str) -> str:
    if text not in ("fast", "medium", "accurate"):
        raise BenchUsageError("--profile is fast, medium or accurate")
    return text


def _split(text: str) -> str:
    if text not in ("test", "dev"):
        raise BenchUsageError("--split is test or dev")
    return text


type _Flag = tuple[str, bool, Callable[[str], object]]

_COMMANDS: Final[dict[str, tuple[_Flag, ...]]] = {
    "audit": (("--bundle", True, Path),),
    "run": (
        ("--bundle", True, Path),
        ("--model", True, Path),
        ("--comparator", False, Path),
        ("--selection-plan", False, _plan_ref),
        ("--own-recordings", False, Path),
        ("--native-archive", False, Path),
        ("--attempt", False, _attempt),
        ("--out", True, Path),
    ),
    "eval-policy": (
        ("--bundle", True, Path),
        ("--model", True, Path),
        ("--out", True, Path),
        ("--split", False, _split),
        ("--force", False, bool),
    ),
    "replay": (("--bundle", True, Path), ("--run", True, Path), ("--out", True, Path)),
    "compare": (
        ("--bundle", True, Path),
        ("--run-a", True, Path),
        ("--run-b", True, Path),
        ("--basis", True, _basis),
        ("--run-log", True, _plan_ref),
        ("--out", True, Path),
    ),
    "select": (
        ("--bundle", True, Path),
        ("--plan", True, _plan_ref),
        ("--cost-evidence", True, Path),
        ("--run-log", True, _plan_ref),
        ("--run", True, Path),
        ("--out", True, Path),
    ),
    "make-card": (
        ("--model", True, Path),
        ("--out", True, Path),
        ("--profile", False, _profile),
        ("--inventory", False, Path),
        ("--card-id", False, str),
        ("--notes", False, str),
        ("--force", False, bool),
    ),
}


def build_parser() -> argparse.ArgumentParser:
    """``ser bench {audit,run,eval-policy,replay,compare,select,make-card}`` with the flags of ``USAGE``.

    ``exit_on_error=False`` and ``add_help=False``: the command maps every parse error
    to ``BenchUsageError`` and handles ``--help`` itself. A flag given twice (other
    than ``--run`` of ``select``), an unknown flag, a missing required flag or a stray
    argument is a usage error, and so is a ``COMMIT:PATH`` (``--selection-plan``,
    ``--plan``, ``--run-log``) that ``designation.parse_plan_ref`` refuses, or an
    ``--attempt`` other than exactly 32 lowercase hexadecimal digits (checked with
    ``re.fullmatch``, never a ``$`` anchor, so a trailing newline is refused).
    """
    parser = _Parser(prog="ser bench", add_help=False, allow_abbrev=False, exit_on_error=False)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    for name, flags in _COMMANDS.items():
        sub = commands.add_parser(name, add_help=False, allow_abbrev=False, exit_on_error=False)
        for flag, required, kind in flags:
            if name == "select" and flag == "--run":
                sub.add_argument(flag, dest="runs", action="append", required=True, type=kind)
            elif flag == "--force":
                sub.add_argument(flag, action=_OnceFlag, nargs=0, default=None)
            else:
                sub.add_argument(flag, action=_Once, required=required, type=kind, default=None)
    return parser


def _parse(argv: Sequence[str]) -> argparse.Namespace:
    try:
        return build_parser().parse_args(list(argv))
    except argparse.ArgumentError as error:
        raise BenchUsageError(str(error)) from None


def _execute(
    arguments: argparse.Namespace, out: io.StringIO, repository: GitRepository | None
) -> int:
    """The subcommand; what it prints goes to ``out``, kept only on status 0 or 2."""
    from ser._internal.bench import replay, run
    from ser._internal.bench.audit import render_audit, run_audit
    from ser._internal.bench.bundle import load_bundle

    if arguments.command == "make-card":
        from ser._internal.bench.make_card import make_model_card

        make_model_card(
            arguments.model,
            arguments.out,
            inventory_path=arguments.inventory,
            card_id=arguments.card_id,
            notes=arguments.notes,
            profile=arguments.profile,
            force=arguments.force is True,
        )
        return 0

    if arguments.command == "eval-policy":
        from ser._internal.bench.errors import AuditFailedError
        from ser._internal.bench.eval_policy import eval_policy

        try:
            digest = eval_policy(
                arguments.bundle,
                arguments.model,
                arguments.out,
                split=arguments.split or "test",
                force=arguments.force is True,
            )
        except AuditFailedError as error:
            out.write(render_audit(error.audit))
            return 2
        out.write(f"policy_eval_sha256={digest}\n")
        return 0

    if arguments.command == "audit":
        audit = run_audit(load_bundle(arguments.bundle), None)
        out.write(render_audit(audit))
        return 0 if audit.passed else 2
    if arguments.command == "run":
        request = run.RunRequest(
            bundle=arguments.bundle,
            model=arguments.model,
            comparator=arguments.comparator,
            out=arguments.out,
            selection_plan=arguments.selection_plan,
            own_recordings=arguments.own_recordings,
            native_archive=arguments.native_archive,
            attempt=arguments.attempt,
        )
        outcome = run.run_benchmark(request, repository=repository)
        out.write(render_audit(outcome.audit))
        if outcome.report_sha256 is None:
            return 2
        out.write(
            f"model_inventory_rows={outcome.model_inventory_rows} "
            f"comparator_inventory_rows={outcome.comparator_inventory_rows}\n"
        )
        out.write(f"report_sha256={outcome.report_sha256}\n")
        return 0
    if arguments.command == "replay":
        replayed = replay.replay_run(
            arguments.bundle, arguments.run, arguments.out, repository=repository
        )
        out.write(f"report_sha256={replayed.report_sha256}\n")
        return 0
    if arguments.command == "compare":
        digest = replay.compare_runs(
            arguments.bundle,
            arguments.run_a,
            arguments.run_b,
            arguments.basis,
            arguments.out,
            run_log=arguments.run_log,
            repository=repository,
        )
        out.write(f"comparison_sha256={digest}\n")
        return 0
    digest = replay.select_candidates(
        arguments.bundle,
        arguments.plan,
        arguments.cost_evidence,
        arguments.runs,
        arguments.out,
        run_log=arguments.run_log,
        repository=repository,
    )
    out.write(f"selection_sha256={digest}\n")
    return 0


def run_bench_command(
    argv: Sequence[str],
    *,
    stdout: TextIO,
    stderr: TextIO,
    repository: GitRepository | None = None,
) -> int:
    """Runs one ``ser bench`` subcommand; ``argv`` excludes ``ser bench`` itself.

    ``--help`` anywhere: ``HELP`` on ``stdout``, status 0, nothing else read. A usage
    error: ``USAGE`` then ``ser-bench: error: usage`` on ``stderr``, status 1. Any other
    ``BenchError``: only ``ser-bench: error: <code>`` on ``stderr``, status 1. Every
    command writes to a buffer copied to ``stdout`` only on status 0 or 2, so a refused
    run leaves ``stdout`` empty. Refusal precedence is ``run_benchmark``'s, with
    ``usage`` first. ``repository`` is passed to the command that reads a plan or a run
    log (decision 10).

    The analyser's notice that a legacy pickle model is deprecated is not printed: the
    comparator is that pickle by design (decision 3) and its card says so. Any other
    warning is left to Python's warning filters.
    """
    if "--help" in argv:
        stdout.write(HELP)
        return 0
    buffered = io.StringIO()
    try:
        arguments = _parse(argv)
        from ser._internal.analysis.artifact import LEGACY_MODEL_NOTICE

        with warnings.catch_warnings():
            # The filter's pattern is compiled ignoring case; the group restores it.
            exact = f"(?-i:{re.escape(LEGACY_MODEL_NOTICE)})" + r"\Z"
            warnings.filterwarnings("ignore", message=exact, category=FutureWarning)
            status = _execute(arguments, buffered, repository)
    except BenchUsageError:
        stderr.write(USAGE + "ser-bench: error: usage\n")
        return 1
    except BenchError as error:
        stderr.write(f"ser-bench: error: {error.code}\n")
        return 1
    stdout.write(buffered.getvalue())
    return status


__all__ = ["HELP", "USAGE", "build_parser", "run_bench_command"]
