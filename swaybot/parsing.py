"""Small parsing helpers shared across brain/explorer modules.

These live in a leaf module (no internal dependencies) so that low-level
components like ``LLMBrain`` can reuse them without pulling in the agent
stack via ``explorer`` (which imports ``Agent``).

Text mode (prose/XML tool-call recovery) was removed 2026-12-24 — see
PRINCIPLES.md. What remains serves the str-shorthand / prose channel of
native function-calling stacks: JSON action parsing, the prose safety
valves, and the tag stripping that keeps tool syntax out of user-facing
answers.
"""

import json
import re
from typing import Any


def strip_markdown_fences(raw: str) -> str:
    """Remove leading/trailing ``` markdown fences if present."""
    raw = raw.strip()
    if not raw.startswith("```"):
        return raw
    lines = raw.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_exploration_response(raw: str) -> dict[str, Any]:
    """Parse a JSON response expected to contain task and hypothesis."""
    raw = strip_markdown_fences(raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}

    if not isinstance(data, dict):
        return {}

    return {
        "task": data.get("task", data.get("explore", "")),
        "hypothesis": data.get("hypothesis", ""),
    }


# Matches prose-embedded tool tags the model emits instead of native tool
# calls, e.g. ``<KB_search_bm25 query="gold card">``: any ``<Name ...>`` /
# ``<Name .../>`` / ``</Name>`` tag. Used to KEEP such tags out of
# user-facing answers (strip_prose_tool_tags), not to execute them.
PROSE_TOOL_TAG_RE = re.compile(
    r"</?[A-Za-z_][\w-]*(?:\s+[^<>]*?)?\s*/?>", re.DOTALL
)


def strip_prose_tool_tags(prose: str) -> str:
    """Remove prose-embedded tool tags (``<ToolName ...>`` / ``</ToolName>``)
    from a string, collapsing the gaps they leave so the surrounding text
    stays readable. Used when prose carrying such tags is about to be sent to
    the user as a final_answer (the tags are tool-call syntax, not an answer).

    Leaves any text the model wrote around the tags intact.
    """
    cleaned = PROSE_TOOL_TAG_RE.sub(" ", prose)
    # Collapse runs of whitespace left by the removal.
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
    return cleaned.strip()


def parse_action(raw: str, perception: dict) -> dict[str, Any]:
    """Parse a JSON action object out of model text, or wrap it as a
    fallback action.

    This is the str-shorthand channel of :func:`swaybot.models.normalize_response`
    (and backends that answered with prose instead of a structural tool call).
    A JSON object with a ``name`` key IS an action; anything else is prose
    and goes to :func:`fallback_action`. No prose tool-call recovery: an
    action that did not arrive structurally or as clean JSON is not one.
    """
    raw = strip_markdown_fences(raw)

    try:
        action = json.loads(raw)
    except json.JSONDecodeError:
        return fallback_action(perception, raw)

    if not isinstance(action, dict) or "name" not in action:
        return fallback_action(perception, raw)

    return action


def parse_plan(raw: str) -> dict[str, Any]:
    raw = strip_markdown_fences(raw)

    try:
        plan = json.loads(raw)
    except json.JSONDecodeError:
        return {"name": "plan", "args": {"steps": []}}

    if isinstance(plan, list) and all(isinstance(s, str) for s in plan):
        return {"name": "plan", "args": {"steps": plan}}
    if isinstance(plan, dict):
        steps = plan.get("steps", plan.get("plan", []))
        if isinstance(steps, list) and all(isinstance(s, str) for s in steps):
            return {"name": "plan", "args": {"steps": steps}}

    return {"name": "plan", "args": {"steps": []}}


# Safety valve for pathological model output; shared by fallback_action
# and the brain's prose->final_answer recovery.
PROSE_CAP_CHARS = 4000


def fallback_action(perception: dict, raw: str) -> dict[str, Any]:
    if perception["step"] + 1 >= perception["max_steps"]:
        return {"name": "done", "args": {}}
    # The model emitted prose instead of a parseable tool call. This is common
    # for reasoning models whose visible-content budget is eaten by reasoning
    # tokens, so the final_answer tool call is never emitted. Rather than
    # truncate to 200 chars (which causes a "you got cut off" -> re-emit loop),
    # pass the full prose through as the user-facing message so the turn
    # completes. A generous cap only guards against pathological output.
    message = (raw or "").strip()
    if len(message) > PROSE_CAP_CHARS:
        message = message[:PROSE_CAP_CHARS]
    return {"name": "echo", "args": {"message": message}}


def is_explicit_tool_call(raw: str) -> bool:
    """True when ``raw`` itself encodes a JSON action object — as opposed
    to prose that ``fallback_action`` wrapped into an echo. Used to keep
    the prose->final_answer recovery from hijacking genuine echo tool
    calls (structural tool calls carry their text in ``response.text``)."""
    try:
        data = json.loads(strip_markdown_fences(raw))
    except json.JSONDecodeError:
        return False
    return isinstance(data, dict) and "name" in data
