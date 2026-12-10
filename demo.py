"""Three ways to trim an agent's history, and what a model provider would make of each.

    python demo.py

No install, no API key, no network. The session is made up. Every row is asserted, so
the demo fails loudly if any of it stops being true.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import cutsafe


def last_n(messages):
    """Keep the last 12 messages."""
    return messages[-12:]


def keeps_pairs(messages):
    """The usual fix: keep the system prompt, never start on a tool result."""
    system, rest = messages[:1], messages[1:]
    tail = rest[-12:]
    while tail and tail[0]["role"] == "tool":
        tail = tail[1:]
    return system + tail


def repair_then_fit(messages):
    """Pair every call with a result first, then drop whole turns to a token budget."""
    return cutsafe.fit(cutsafe.repair(messages), max_tokens=1500)


def main():
    reports = {}
    for fn in (last_n, keeps_pairs, repair_then_fit):
        print("\n" + "=" * 78)
        print(f"{fn.__name__}: {fn.__doc__}")
        print("=" * 78)
        reports[fn.__name__] = report = cutsafe.stress(fn)
        print(report.explain())

    print("\n" + "=" * 78)
    print("histories with a problem (API would reject, or something silently lost)")
    print(f"  {'history code':<18}{'healthy':>10}{'crashed':>10}{'queued':>10}")
    for name, report in reports.items():
        cells = [f"{report.failed(g)}/{n}" for g, n in report.tried.items()]
        print(f"  {name:<18}" + "".join(f"{c:>10}" for c in cells))
    print("crashed and queued histories are already unsendable before any trimming:")
    print("some part of your code has to heal them, or the session stays stuck.")

    naive, usual, fixed = reports.values()
    assert naive.failed("turn") > 0
    assert any(f.reason == "lost_system" for f in naive.failures)
    assert usual.failed("turn") == 0
    assert usual.failed("crashed") == usual.tried["crashed"]
    assert usual.failed("queued") == usual.tried["queued"]
    assert fixed.ok and fixed.changed > 0

    print("\nNow point it at your own code:  python -m cutsafe stress your_module:your_function")


if __name__ == "__main__":
    main()
