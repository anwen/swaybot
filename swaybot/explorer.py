from dataclasses import dataclass

from .agent import Agent
from .brain import DEFAULT_EXPLORATION_TASKS, EchoBrain
from .memory import format_memory_bullets
# 显式再导出：tests/test_explorer.py 与外部调用方从 explorer 取这个符号。
from .parsing import parse_exploration_response as parse_exploration_response
from .reflection import Reflector
from .task_state import Environment


@dataclass
class ExplorationTask:
    """A self-generated task for the agent to run."""

    task: str
    hypothesis: str = ""

    def to_dict(self) -> dict:
        return {"task": self.task, "hypothesis": self.hypothesis}


class Explorer:
    """Generate and run small exploratory tasks when no user task is given."""

    def __init__(self, agent: Agent, max_steps: int = 5):
        self.agent = agent
        self.max_steps = max_steps
        self._default_index = 0

    def generate_task(self) -> ExplorationTask:
        """Ask the brain for a curiosity-driven task, or pick a default."""
        memory_context = self._memory_summary()
        candidate_hypotheses = self._candidate_hypotheses_from_memory()
        perception = {
            "task": "Generate an exploratory task",
            "exploring": True,
            "memory_context": memory_context,
            "candidate_hypotheses": candidate_hypotheses,
            "tool_descriptions": self.agent.tools.schemas(),
            "available_tools": self.agent.tools.names(),
        }

        # EchoBrain ignores the prompt, so short-circuit if we already have
        # concrete questions or contradictions to investigate.
        if candidate_hypotheses and isinstance(self.agent.brain, EchoBrain):
            return ExplorationTask(
                task=str(candidate_hypotheses[0]),
                hypothesis="Investigate this open question or contradiction.",
            )

        action = self.agent.brain.think(perception, self.agent.tools.names())
        args = action.get("args", {}) if isinstance(action, dict) else {}
        task_text = args.get("task") if isinstance(args, dict) else None
        hypothesis = args.get("hypothesis", "") if isinstance(args, dict) else ""
        if task_text:
            return ExplorationTask(task=str(task_text), hypothesis=str(hypothesis))

        if candidate_hypotheses:
            return ExplorationTask(
                task=str(candidate_hypotheses[0]),
                hypothesis="Investigate this open question or contradiction.",
            )
        return self._default_task()

    def run(self, max_steps: int | None = None) -> tuple[ExplorationTask, Environment]:
        """Generate a task and run the agent on it."""
        if self.agent.memory is not None and self.agent.reflector is None:
            self.agent.reflector = Reflector(self.agent.memory)
        task = self.generate_task()
        env = self.agent.run(
            task.task,
            max_steps=max_steps or self.max_steps,
            reflect=True,
            plan=False,
            hypothesis=task.hypothesis,
        )
        return task, env

    def _default_task(self) -> ExplorationTask:
        data = DEFAULT_EXPLORATION_TASKS[self._default_index]
        self._default_index = (self._default_index + 1) % len(DEFAULT_EXPLORATION_TASKS)
        return ExplorationTask(**data)

    def _memory_summary(self) -> str:
        if self.agent.memory is None:
            return ""
        long_term = self.agent.memory.query(scope="long_term", limit=10)
        if not long_term:
            return ""
        return format_memory_bullets(long_term)

    def _candidate_hypotheses_from_memory(self) -> list[str]:
        """Pull unresolved questions and contradictions from long-term memory."""
        if self.agent.memory is None:
            return []
        seen: set[str] = set()
        candidates: list[str] = []
        for kind in ("question", "contradiction"):
            for mem in self.agent.memory.query(kind=kind, scope="long_term", limit=20):
                content = getattr(mem, "content", "")
                # Lifecycle gate: skip entries already settled or being
                # tested (the old tag-based dedup never matched — tags held
                # task names, never question content).
                if getattr(mem, "status", "open") != "open":
                    continue
                if content and content not in seen:
                    seen.add(content)
                    candidates.append(content)
        return candidates
