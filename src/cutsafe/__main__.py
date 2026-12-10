"""``python -m cutsafe``: stress your history code, or check and repair saved sessions."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .repair import repair_detailed
from .stress import GROUPS, HistoryFunction, stress
from .validate import validate


def load_sessions(path: str) -> list[tuple[str, Any]]:
    """(label, messages) pairs from a .json or .jsonl file."""
    # utf-8-sig: Windows PowerShell writes a byte order mark.
    text = Path(path).read_text(encoding="utf-8-sig")
    if path.endswith(".jsonl"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        if rows and isinstance(rows[0], dict) and "messages" in rows[0]:
            return [(f"{path}#{n}", row.get("messages")) for n, row in enumerate(rows, 1)]
        return [(path, rows)] if rows else []
    data = json.loads(text)
    return [(path, data.get("messages") if isinstance(data, dict) else data)]


def load_function(target: str) -> HistoryFunction:
    """``package.module:function`` or ``path/to/file.py:function``."""
    where, colon, name = target.rpartition(":")
    if not colon or not where:
        raise ValueError(f"expected module:function or file.py:function, got {target!r}")
    if where.endswith(".py"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(where)))
        spec = importlib.util.spec_from_file_location("cutsafe_target", where)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        sys.path.insert(0, os.getcwd())
        module = importlib.import_module(where)
    fn: HistoryFunction = getattr(module, name)
    return fn


def command_function(command: str) -> HistoryFunction:
    """A history function written in any language: JSON on stdin, JSON on stdout."""

    def run(messages: list[dict[str, Any]]) -> Any:
        done = subprocess.run(
            command,
            shell=True,  # the command line is the user's own, typed by them
            input=json.dumps(messages),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if done.returncode:
            raise RuntimeError(f"command exited {done.returncode}: {done.stderr.strip()[-300:]}")
        return json.loads(done.stdout)

    return run


def _stress(args: argparse.Namespace) -> int:
    if bool(args.target) == bool(args.cmd):
        raise ValueError("give either module:function or --cmd, not both and not neither")
    fn = command_function(args.cmd) if args.cmd else load_function(args.target)
    history = None
    if args.history:
        sessions = load_sessions(args.history)
        if len(sessions) != 1:
            raise ValueError(f"{args.history} has {len(sessions)} sessions; pass one")
        history = sessions[0][1]
        if history is None:  # None would silently test the built-in sample instead
            raise ValueError(f"no messages in {args.history}")
    report = stress(fn, history, args.format, only=args.only)
    print(report.explain())
    if args.save and report.failures:
        cases = [
            {"group": f.group, "reason": f.reason, "input": f.input, "output": f.output}
            for f in report.failures
        ]
        Path(args.save).write_text(json.dumps(cases, indent=1, default=repr), encoding="utf-8")
        print(f"failing histories written to {args.save}")
    return 0 if report.ok else 1


def _check(args: argparse.Namespace) -> int:
    total = broken = 0
    for path in args.paths:
        try:
            sessions = load_sessions(path)
        except (OSError, ValueError, AttributeError) as error:
            total += 1
            broken += 1
            print(f"{path}: unreadable: {error}")
            continue
        for label, messages in sessions:
            total += 1
            try:
                report = validate(messages, args.format)
            except (TypeError, ValueError, AttributeError) as error:
                broken += 1
                print(f"{label}: unreadable: {error}")
                continue
            if not report.ok:
                broken += 1
                print(f"{label}: {report.explain()}")
    print(f"{total} session(s), {broken} broken")
    if not total:
        return 2
    return 1 if broken else 0


def _repair(args: argparse.Namespace) -> int:
    sessions = load_sessions(args.path)
    if len(sessions) != 1:
        raise ValueError(f"{args.path} has {len(sessions)} sessions; repair one at a time")
    messages, fixes = repair_detailed(sessions[0][1], args.format)
    for fix in fixes:
        print(fix, file=sys.stderr)
    print(json.dumps(messages, indent=1))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cutsafe", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    formats = ["auto", "openai", "anthropic"]

    run = commands.add_parser("stress", help="test your trimming, compaction or resume code")
    run.add_argument("target", nargs="?", help="module:function or file.py:function")
    run.add_argument("--cmd", help="shell command: history JSON on stdin, result on stdout")
    run.add_argument("--history", help="your own clean transcript (.json or .jsonl)")
    run.add_argument("--format", choices=formats, default="auto")
    run.add_argument("--only", action="append", choices=list(GROUPS), help="repeatable")
    run.add_argument("--save", help="write the failing histories to this JSON file")
    run.set_defaults(handler=_stress)

    check = commands.add_parser("check", help="find broken sessions in saved transcripts")
    check.add_argument("paths", nargs="+")
    check.add_argument("--format", choices=formats, default="auto")
    check.set_defaults(handler=_check)

    fix = commands.add_parser("repair", help="print a repaired copy of one saved session")
    fix.add_argument("path")
    fix.add_argument("--format", choices=formats, default="auto")
    fix.set_defaults(handler=_repair)

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a cp1252 console must not crash the report
        sys.stdout.reconfigure(errors="replace")
    try:
        code: int = args.handler(args)
    except (OSError, ValueError, TypeError, ImportError, AttributeError) as error:
        print(f"cutsafe: {error}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
