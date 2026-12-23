# SwayBot

> A lightweight agent that learns to grow and evolve on its own.

SwayBot is designed to be small in footprint, clear in structure, and open-ended in capability. Instead of trying to do everything at once, it starts with a minimal core and learns to extend itself—adding skills, refining behavior, and adapting to new tasks through experience.

## Vision

We believe the next generation of agents should not be giant monoliths. They should be:

- **Lightweight** — easy to run, easy to understand, easy to modify.
- **Elegant** — every part has a reason to exist.
- **Self-improving** — able to observe, remember, and evolve its own behavior over time.

SwayBot is an experiment in making that kind of agent real.

## Core Ideas

- **Minimal core, growing surface** — start small, expand by learning rather than hard-coding.
- **Experience as structure** — the agent turns what it learns into reusable patterns, tools, and workflows.
- **Human-aligned evolution** — growth is guided by intent, feedback, and clear boundaries.

## Getting Started

SwayBot is built with Python 3.10+ and has no required runtime dependencies.

```bash
# Clone the repository
git clone https://github.com/askender/swaybot.git
cd swaybot

# Install in editable mode
pip install -e .

# Run the agent
python -m swaybot "count to 3" --max-steps 5
```

### Running tests

```bash
pip install -e ".[dev]"
pytest
```

The benchmark-adapter tests additionally need tau2-bench / MiniHack environments that are not packaged as extras; in an env without them a handful of tests fail at import (an environment difference, not a regression).

## Architecture

The minimal loop is `perceive → think → act → observe → loop`:

- `Environment` (in `swaybot/task_state.py`) holds the task, step counter, and observation history.
- `Brain` (in `swaybot/brain.py`) decides the next action. `EchoBrain` is the default deterministic brain and requires no API key.
- `ToolRegistry` dispatches actions to tools. Built-ins include `echo`, `add`, `done`, `final_answer`, `env_info`, `todo_read`/`todo_write`, `web_search`/`web_fetch`, and workspace/shell tools (`read_file`, `write_file`, `edit_file`, `list_directory`, `search_files`, `grep`, `run_shell_command`); filesystem and shell access is gated by the permission mode.
- `Agent` wires them together and runs until the task signals completion or the step budget is exhausted.

The CLI supports `--brain {echo,llm}`, `--reflect`, `--plan`, `--explore`, `--permission-mode {read-only,workspace-write,danger}`, `--output-format {text,json}`, memory paths via `--data-dir` / `--memory` / `--no-memory`, and life/evolution flags (`--life`, `--auto-evolve`, `--allow-soul-edit`); `python -m swaybot --help` has the full list.

## Skills

SwayBot loads a skill library from `./skills` by default (override with `--skills`). Each skill is a Markdown file (nanobot-style `skills/<name>/SKILL.md` or flat `skills/*.md`) with YAML frontmatter (`name`, `description`, `tags`). On each turn, skills whose name, description, or tags match the task are injected into the system prompt.

## Memory

SwayBot can optionally keep a `MemoryStore` to record experiences, facts, theories, conjectures, and inspirations. Memories are scoped as either `short_term` (raw per-run experiences) or `long_term` (validated knowledge produced by reflection). Each memory carries source, evidence, credibility, surprise, and tags so the agent can later retrieve relevant long-term context or search for counterexamples. Short-term steps are auto-compacted (summarized into long-term memories) when they exceed a step or context-size budget — on by default, disable with `--no-compaction`.

```python
from swaybot import Agent, MemoryStore

store = MemoryStore(path="~/.swaybot/memory.json")
agent = Agent(memory=store)
agent.run("explore a topic", max_steps=5)
```

## Reflection

After a run, SwayBot can reflect on what happened: summarize the experience, flag surprising events, detect contradictions in memory, and verify claims against stored facts. Reflections are stored as `long_term` `theory` memories, creating a self-improving loop where raw experience gradually turns into structured knowledge.

```bash
python -m swaybot "explore colors" --max-steps 5 --reflect
```

Output reads as readable tool calls:

```text
Step 1: echo(message="thinking...") → thinking...
Step 2: done() → finished
```

## LLM Brain

SwayBot can use an OpenAI-compatible chat model as its brain. Install the optional dependency and run with `--brain llm`:

```bash
pip install -e ".[llm]"
export SWAYBOT_API_KEY="your-key"
export SWAYBOT_API_BASE="https://api.example.com/v1"
export SWAYBOT_MODEL="your-model"
python -m swaybot "What is 2+2?" --brain llm --max-steps 3 --reflect
```

Alternatively, create a `.env` file (see `.env.example`) in the project root. The CLI loads it automatically. By default, memory is persisted to `~/.swaybot/memory.json`; use `--data-dir` or `--memory` to customize the location, or `--no-memory` to disable persistence.

The default brain remains `EchoBrain`, so the core package stays dependency-free.

## Self-Evolution & Life Mode

SwayBot can run its own growth loop: pick open questions from memory, design falsifiable experiments for them (executable in the sandbox, seeing the real tool surface), execute, adjudicate against the stated success criteria, and record everything — conjectures are first-class beliefs whose credibility moves with evidence; inconclusive questions decompose into sharper sub-questions; periodic dreams consolidate experiments into theories without running new ones; a slow, gated soul channel proposes digests of stable knowledge as diffs requiring explicit approval. Two sediment views are maintained automatically: `knowledge.md` (beliefs ranked by credibility with evidence trails) and `curiosity.md` (the open-question priority list).

```bash
# continuous self-directed life until interrupted (Ctrl-C): explore, wonder, dream
python -m swaybot --life "探索：我是谁？这个世界是怎样的？我做什么是有价值的？" --brain llm
```

## HTTP API & WebUI

Run the server with:

```bash
pip install -e ".[api]"
python -m swaybot.api
```

It exposes an OpenAI-compatible `/v1/chat/completions` endpoint (including SSE streaming), session messages/history, and a long-running goal coordinator under `/v1/goals`.

## Status & Benchmarks (2026-12)

Scores live in `BENCHES.md` — the single source of truth, with per-row attribution and negative results recorded as-is. Recent formal numbers, all on `glm-5.3-flash`:

- tau3-bench `banking_knowledge`, 97/97 tasks, single run: **0.165** (16 passed); airline **0.800** and retail **0.450–0.550** on n=20 samples. The retail figures were later found to be mostly a measurement artifact — the NL-assertion judge's replies failed to parse on 6–7 of the 10 assertion-bearing tasks in each run; re-judging the same trajectories with the fixed judge gives 0.650 and 0.700 (a measurement correction, not a fresh run — see `BENCHES.md`); a fresh 3-run baseline on the current stack is **0.767** (17, 15 and 14 of 20). Single-run noise is ±2–3 tasks (user-simulator path divergence). These runs use glm-5.3-flash on both agent and user-simulator sides, while the official tau3 table uses GPT-5.2(low) as the user simulator, so the two are **not directly comparable** and these numbers are not placed against the official pass^1 table.
- A per-task census of the 81 banking failures (`experiments/tau3-improve-20261024/CENSUS.md`) puts the dominant failure mechanism at required tool calls that are never established (58 of 81 involve this, 33 with no parameter error at all), concentrated in long tasks (pass rate falls from 53% to 4% as the golden action count grows).
- NetHack/MiniHack: experience injection helps only near the model's capability edge (Room 1/4 → 4/4). A three-mode ablation on Wield (perception / harness-computed / model-written code) pointed the same way — only the harness-computed variant cleared the task — but none of those modes has a committed script, so `BENCHES.md` flags that result as non-reproducible. The reproducible successor is `benchmarks/nethack/navigation.py`; its runner and results are in `experiments/nethack-modes-20261223/`.

Cross-benchmark conclusion: route unstable symbolic/spatial computation to deterministic code and leave semantic decisions to the model; neither harness forcing nor knowledge injection makes up a base execution-capability gap (knowledge injection flipped 0/20 held-out tasks, explicit thinking 0/20, forced harness mechanisms 0/39 — each recorded as a negative result in `BENCHES.md`).

## Documentation

- `AGENTS.md` — entry point for coding agents working in this repo (hard rules, doc map, environment facts).
- `PRINCIPLES.md` / `SOUL.md` — engineering principles; the agent's growth charter.
- `BENCHES.md` — benchmark ledger (the only source of score truth).
- `TODO.md` — current status and next steps.
- Experiment reports: `experiments/*/REPORT.md` (tau3 campaign v2–v10, knowledge-transfer A/B, NetHack/MiniHack generalization, RSI ladder, …), plus `experiments/tau3-improve-20261024/CAMPAIGN.md` and `CENSUS.md`.

## Repo Hygiene

- `scripts/scan_secrets.py` + `scripts/install_hooks.sh` — zero-dependency credential scanner wired as pre-commit/pre-push hooks (output is masked, never full values).
- `scripts/check_ledger.py` — verifies that every path cited in `BENCHES.md` exists and is git-tracked.

## Roadmap

- [x] Define the minimal agent loop
- [x] Build memory primitives
- [x] Build reflection primitives
- [x] Add LLM-powered reasoning
- [x] Add self-improvement mechanisms
- [ ] Document growth patterns and examples

## License

MIT © 2026 anwen
