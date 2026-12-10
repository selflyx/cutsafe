import json
import sys

import pytest

import cutsafe
from cutsafe.__main__ import main

FORMATS = ["openai", "anthropic"]


def kinds(report):
    return {(f.group, f.reason) for f in report.failures}


@pytest.mark.parametrize("fmt", FORMATS)
def test_sample_is_a_valid_history(fmt):
    assert cutsafe.validate(cutsafe.sample(fmt), fmt).violations == ()


@pytest.mark.parametrize("fmt", FORMATS)
def test_doing_nothing_passes_healthy_turns_and_fails_interruptions(fmt):
    report = cutsafe.stress(lambda m: m, provider=fmt)
    assert report.failed("turn") == 0
    assert report.failed("crashed") == report.tried["crashed"] > 0
    assert report.failed("queued") == report.tried["queued"] > 0
    assert report.changed == 0
    assert "never changed a healthy history" in report.explain()


def test_plain_slicing_is_caught_twice():
    report = cutsafe.stress(lambda m: m[-12:])
    assert ("turn", "rejected") in kinds(report)
    assert ("turn", "lost_system") in kinds(report)
    assert "preceeding" in report.explain()
    assert not report


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("budget", range(100, 3000, 100))
def test_repair_then_fit_never_sends_a_broken_or_lossy_history(fmt, budget):
    report = cutsafe.stress(lambda m: cutsafe.fit(cutsafe.repair(m), budget), provider=fmt)
    # Too small a budget may raise ContextBudgetError. It must never send less than
    # the model needs, and never something the API refuses.
    assert {reason for _, reason in kinds(report)} <= {"raised"}
    assert all("ContextBudgetError" in f.detail for f in report.failures)
    if budget >= 700:
        assert report.ok, report.explain()


@pytest.mark.parametrize("fmt", FORMATS)
def test_fit_keeps_unread_results_behind_a_queued_message(fmt):
    big = "x" * 4000
    if fmt == "openai":
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": big},
            {"role": "user", "content": "and hurry"},
        ]
    else:
        use = {"type": "tool_use", "id": "c1", "name": "f", "input": {}}
        result = {"type": "tool_result", "tool_use_id": "c1", "content": big}
        history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [use]},
            {"role": "user", "content": [result]},
            {"role": "user", "content": "and hurry"},
        ]
    with pytest.raises(cutsafe.ContextBudgetError):
        cutsafe.fit(history, 200, fmt)
    assert cutsafe.fit(history, 5000, fmt) == history


def test_dropping_the_newest_message_is_caught():
    report = cutsafe.stress(lambda m: cutsafe.repair(m[:-1]), only=["turn"])
    assert ("turn", "lost_unread") in kinds(report)


def test_returning_nothing_is_not_a_pass():
    report = cutsafe.stress(lambda m: [], only=["turn"])
    assert report.failed("turn") == report.tried["turn"]


def test_replacing_a_real_result_with_a_placeholder_is_caught():
    def forget_results(messages):
        return [{**m, "content": "unavailable"} if m["role"] == "tool" else m for m in messages]

    assert ("turn", "lost_unread") in kinds(cutsafe.stress(forget_results, only=["turn"]))


def test_shortening_a_long_tool_output_is_allowed():
    def shorten(messages):
        messages = cutsafe.repair(messages)
        return [{**m, "content": m["content"][:80]} if m["role"] == "tool" else m for m in messages]

    report = cutsafe.stress(shorten)
    assert report.ok, report.explain()
    assert report.changed > 0


def test_user_code_that_raises_or_returns_junk_is_a_finding_not_a_crash():
    def boom(messages):
        raise KeyError("content")

    assert kinds(cutsafe.stress(boom, only=["turn"])) == {("turn", "raised")}
    assert kinds(cutsafe.stress(lambda m: None, only=["turn"])) == {("turn", "raised")}


def test_a_function_that_mutates_its_input_cannot_affect_later_histories():
    def mutate(messages):
        for message in messages:
            message["content"] = "gone"
        return messages

    history = cutsafe.sample()
    before = json.dumps(history)
    report = cutsafe.stress(mutate, history)
    assert json.dumps(history) == before
    assert all("gone" not in json.dumps(f.input) for f in report.failures)


def test_async_history_functions_are_awaited():
    async def resume(messages):
        return cutsafe.repair(messages)

    report = cutsafe.stress(resume)
    assert report.ok, report.explain()


def test_broken_base_history_and_unknown_group_are_refused():
    with pytest.raises(cutsafe.InvalidHistoryError):
        cutsafe.stress(lambda m: m, cutsafe.sample()[:3])
    with pytest.raises(ValueError, match="unknown group"):
        cutsafe.stress(lambda m: m, only=["nope"])


# --- command line -----------------------------------------------------------


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def test_stress_a_python_file_and_save_failures(tmp_path, capsys):
    (tmp_path / "mine.py").write_text("def trim(m):\n    return m[-12:]\n", encoding="utf-8")
    saved = tmp_path / "failures.json"
    assert main(["stress", f"{tmp_path / 'mine.py'}:trim", "--save", str(saved)]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert json.loads(saved.read_text(encoding="utf-8"))[0]["input"]


def test_stress_a_command_in_any_language(tmp_path, capsys):
    script = tmp_path / "echo.py"
    script.write_text("import sys\nsys.stdout.write(sys.stdin.read())\n", encoding="utf-8")
    command = f'"{sys.executable}" "{script}"'
    assert main(["stress", "--cmd", command, "--only", "turn"]) == 0
    assert "PASS" in capsys.readouterr().out
    script.write_text("print('not json')\n", encoding="utf-8")
    assert main(["stress", "--cmd", command, "--only", "turn"]) == 1
    assert "raised" in capsys.readouterr().out


def test_stress_needs_exactly_one_target(capsys):
    assert main(["stress"]) == 2
    assert main(["stress", "no_such_module:fn"]) == 2
    assert "cutsafe:" in capsys.readouterr().err


def test_check_and_repair_saved_sessions(tmp_path, capsys):
    good = cutsafe.sample(turns=1)
    broken = good[:3]  # ends on a tool call
    log = tmp_path / "log.jsonl"
    rows = [{"messages": good}, {"messages": broken}, {"messages": "junk"}]
    log.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert main(["check", str(log)]) == 1
    out = capsys.readouterr().out
    assert "3 session(s), 2 broken" in out
    assert "log.jsonl#2" in out

    single = write(tmp_path / "one.json", broken)
    assert main(["repair", single]) == 0
    fixed = json.loads(capsys.readouterr().out)
    assert cutsafe.validate(fixed)
    assert main(["check", write(tmp_path / "fixed.json", {"messages": fixed})]) == 0


def test_check_reads_a_file_with_a_byte_order_mark(tmp_path):
    path = tmp_path / "bom.json"
    path.write_text(json.dumps(cutsafe.sample(turns=1)), encoding="utf-8-sig")
    assert main(["check", str(path)]) == 0


def test_nothing_to_test_is_not_a_pass():
    with pytest.raises(ValueError, match="nothing to test"):
        cutsafe.stress(lambda m: m, [])
    with pytest.raises(ValueError, match="nothing to test"):
        cutsafe.stress(lambda m: m, [{"role": "user", "content": "hi"}], only=["crashed"])


def test_a_history_file_without_messages_does_not_fall_back_to_the_sample(tmp_path, capsys):
    (tmp_path / "mine.py").write_text("def same(m):\n    return m\n", encoding="utf-8")
    wrong = write(tmp_path / "wrong.json", {"conversation": []})
    assert main(["stress", f"{tmp_path / 'mine.py'}:same", "--history", wrong]) == 2
    assert "no messages" in capsys.readouterr().err


def test_check_carries_on_past_a_corrupt_file_and_flags_an_empty_one(tmp_path, capsys):
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{", encoding="utf-8")
    good = write(tmp_path / "good.json", cutsafe.sample(turns=1))
    assert main(["check", str(corrupt), good]) == 1
    assert "2 session(s), 1 broken" in capsys.readouterr().out
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main(["check", str(empty)]) == 2
