# cutsafe

**Tests the code that trims, compacts or resumes your agent's history, before it bricks a session.**

Based on [turnsafe](https://github.com/Yasir-Khan-7/turnsafe) by Yasir Khan (MIT).

> **Status:** the rules are **not yet verified against the live APIs**. They come from provider documentation and
> public error reports. **OpenAI Responses and Gemini are not supported yet.**

When a tool call and its result come apart, the model API rejects the request:

```text
`tool_use` ids were found without `tool_result` blocks immediately after
messages with role 'tool' must be a response to a preceeding message with 'tool_calls'
```

The broken history is usually the stored one, so every later request fails too. Public reports show it after
[compaction](https://github.com/use-agent-os/agent-os/issues/3077),
[an interrupted turn](https://github.com/kagent-dev/kagent/issues/2277) and
[a message written between tool results](https://github.com/langchain-ai/langgraph/issues/9556).

Repair libraries fix a history you hand them. cutsafe asks the other question: **does your code produce a
sendable history from every state your agent can be in?**

## Run the demo

```bash
git clone https://github.com/selflyx/cutsafe
cd cutsafe
python demo.py
```

Python 3.10 or newer. Nothing to install, no API key, no network. Windows or Linux.

![python -B demo.py: three ways of preparing a history, and how many of each the API would reject](docs/demo.gif)

The demo runs three ways of preparing a history over a made-up support session:

```text
  history code         healthy   crashed    queued
  last_n                 19/24     17/17     12/12
  keeps_pairs             0/24     17/17     12/12
  repair_then_fit         0/24      0/17      0/12
```

- `last_n` is `messages[-12:]`. It sends orphaned results, and it also drops the system prompt, which raises no error at all.
- `keeps_pairs` is the usual fix. It is fine while nothing goes wrong, and the session stays stuck after an interrupted tool.
- `repair_then_fit` passes.

## Test your own code

Install it into your project's environment:

```bash
python -m pip install git+https://github.com/selflyx/cutsafe
```

Point it at the function that turns your stored history into the messages you send. If yours takes more
arguments, wrap it:

```python
# history_under_test.py
from myagent.history import compact

def run(messages):
    return compact(messages, max_tokens=20_000)
```

```bash
python -m cutsafe stress history_under_test.py:run
```

`async` functions work too. The exit code is 0 for a pass, 1 for findings and 2 for a usage error, so it can
run in CI. Or put it in your test suite:

```python
import cutsafe
from history_under_test import run

def test_history_survives_interruptions():
    report = cutsafe.stress(run)
    assert report.ok, report.explain()
```

**Not Python?** Give it any command that reads the history as JSON on stdin and prints the result on stdout:

```js
// trim.mjs
import {trim} from './history.js';
let raw = '';
for await (const chunk of process.stdin) raw += chunk;
process.stdout.write(JSON.stringify(trim(JSON.parse(raw))));
```

```bash
python -m cutsafe stress --cmd "node trim.mjs" --format openai
```

**Use your own transcript.** The built-in session is about 55 messages. If your limit is higher, nothing gets
trimmed and the report says so. Pass a clean session of your own, a JSON list of messages or `{"messages": [...]}`:

```bash
python -m cutsafe stress history_under_test.py:run --history session.json --save failures.json
```

`failures.json` holds every failing input and what your code returned. It contains your transcript text, so
treat it like the transcript.

## What it checks

Your function is called on three groups of histories, all built from one clean transcript:

| Group | The history your code receives |
|---|---|
| `turn` | A healthy conversation, at each point where you would call the model |
| `crashed` | A tool was running when the process stopped, with none or only some results saved, then the user writes again |
| `queued` | The user writes while a tool is running, so their message lands between the call and its result |

Every answer is checked for four things:

| Finding | Meaning |
|---|---|
| `rejected` | The API would refuse it: unanswered, orphaned, misplaced or duplicate tool results, and for Anthropic the block order rules |
| `lost_unread` | Something the model has not read yet is gone: the new message, or a tool result it is still waiting for |
| `lost_system` | The system prompt is gone (OpenAI format). The API accepts this, which is why it goes unnoticed |
| `raised` | Your code threw, or returned something that is not a message list |

`crashed` and `queued` histories are already unsendable before your code touches them. If a different part of
your system heals them, run `--only turn` here and test that part separately.

A summariser that rewrites results the model has not read yet will show up as `lost_unread`. That is on purpose.

## A session is already stuck

```bash
python -m cutsafe check sessions.jsonl        # which saved sessions would be rejected, and why
python -m cutsafe repair session.json         # prints a repaired copy; the file is not changed
```

A repaired history says a missing tool call "was not executed, or its result was lost" and tells the model not to
assume it succeeded. If the tool writes something (a charge, an email), check what really happened before it runs
again.

In your own agent loop:

```python
import cutsafe

request = cutsafe.fit(cutsafe.repair(messages), max_tokens=150_000)
```

## Limits

- Supported: OpenAI Chat Completions (and compatible APIs) and Anthropic Messages. OpenAI Responses and Gemini
  are not supported yet.
- The rules are not yet verified against the live APIs. They come from provider documentation and from error
  text in public reports; sources are in [docs/rules.md](docs/rules.md). To check them with your own keys, install
  `openai` and `anthropic`, then run `CUTSAFE_LIVE=1 python -m pytest tests/test_live.py`. Without those packages
  the tests are skipped, not passed. `CUTSAFE_OPENAI_MODEL` and `CUTSAFE_ANTHROPIC_MODEL` choose the models.
- It checks the structure of what you send, not whether the model answers well after trimming.
- It does not check Claude's thinking-block prefix rule. See
  [docs/rules.md](docs/rules.md#anthropic-thinking-blocks) if you replay thinking blocks.
- It runs your function on many histories. Do not point it at a function with side effects.

## What we changed

`validate()`, `repair()`, `fit()`, the rule list and most of the test suite are Yasir Khan's work. Selflyx added:

- `stress()`: the harness above, with the `turn`, `crashed` and `queued` groups and the four checks.
- A command line: `stress`, `check` and `repair`, including `--cmd` for code in any language.
- A fix in `fit()`: with a tight budget it could drop tool results the model had not read when a user message
  was queued behind them. It now keeps them together, or raises `ContextBudgetError`.
- `demo.py` and its recording, tests for all of the above, and a Windows job in CI.
- The package is renamed to `cutsafe`.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m mypy
python -m ruff check src tests demo.py
```

## Licence and credit

MIT. Original work Copyright (c) 2026 Yasir Khan, see [LICENSE](LICENSE). Changes are released under the same
licence, see [NOTICE](NOTICE).

Maintained by Selflyx Labs. We build and run production AI for technical teams. [selflyx.com](https://selflyx.com) · hello@selflyx.com
