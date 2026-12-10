"""Three ways to trim an agent's history, and what a model provider would make of each.

    python demo.py

No install, no API key, no network. The session is made up. Every row is asserted, so
the demo fails loudly if any of it stops being true.
"""

import os
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import cutsafe


def last_n(messages):
    return messages[-12:]


def keeps_pairs(messages):
    system, rest = messages[:1], messages[1:]
    tail = rest[-12:]
    while tail and tail[0]["role"] == "tool":
        tail = tail[1:]
    return system + tail


def repair_then_fit(messages):
    return cutsafe.fit(cutsafe.repair(messages), max_tokens=1500)


SCENES = (
    (last_n, "Keep the last 12 messages: messages[-12:]"),
    (keeps_pairs, "The usual fix: keep the system prompt, never start on a tool result"),
    (repair_then_fit, "cutsafe.repair(), then cutsafe.fit() to a token budget"),
)
GROUPS = {
    "turn": "healthy conversation",
    "crashed": "crashed while a tool ran",
    "queued": "message while a tool ran",
}

# Seconds to wait between scenes, for screen recordings. Changes pacing only.
PAUSE = float(os.environ.get("DEMO_PAUSE", "0"))


def wait(share=1.0):
    sys.stdout.flush()
    time.sleep(PAUSE * share)


def first(report, reason):
    return next((f for f in report.failures if f.reason == reason), None)


def main():
    print("An agent's history gets trimmed or resumed. Will the model API accept it?")
    print("Three versions, one made-up support session. No API key, no network.\n")
    wait()
    reports = {}
    for number, (fn, title) in enumerate(SCENES, 1):
        print(f"{number}. {title}")
        wait(0.3)
        reports[fn.__name__] = report = cutsafe.stress(fn)
        for group, label in GROUPS.items():
            print(
                f"   {label:<26}{report.failed(group):>3} of {report.tried[group]} with a problem"
            )
        wait(0.3)
        if rejected := first(report, "rejected"):
            error = rejected.detail.split("documented API error: ")[-1]
            print("   documented API error:")
            print(textwrap.fill(error, 74, initial_indent="     ", subsequent_indent="     "))
        if first(report, "lost_system"):
            print("   and with no error at all: the system prompt is gone")
        print()
        wait()

    print(f"  {'history code':<18}{'healthy':>10}{'crashed':>10}{'queued':>10}")
    for name, report in reports.items():
        cells = [f"{report.failed(g)}/{n}" for g, n in report.tried.items()]
        print(f"  {name:<18}" + "".join(f"{c:>10}" for c in cells))
    print("\nCrashed and queued histories are unsendable before any trimming:")
    print("something has to heal them, or the session stays stuck.")
    print("\nYour code:  python -m cutsafe stress your_module:your_function")

    naive, usual, fixed = reports.values()
    assert naive.failed("turn") > 0
    assert first(naive, "lost_system")
    assert usual.failed("turn") == 0
    assert usual.failed("crashed") == usual.tried["crashed"]
    assert usual.failed("queued") == usual.tried["queued"]
    assert fixed.ok and fixed.changed > 0


if __name__ == "__main__":
    main()
