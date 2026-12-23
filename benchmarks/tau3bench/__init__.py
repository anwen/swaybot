"""tau3-bench integration for SwayBot.

Wraps SwayBot's Agent/Brain/ToolRegistry to implement tau2's
``HalfDuplexAgent`` interface so that SwayBot can be evaluated on
multi-turn domain tasks (airline, retail, telecom, banking_knowledge, mock).

Usage::

    python -m benchmarks.tau3bench --domain mock --llm-agent gpt-4o
"""

from __future__ import annotations

import os
from typing import Any

# tau2 reads TAU2_DATA_DIR when it is first imported. Importing this package
# before the caller had a chance to set the variable (run_dev._setup does,
# but only if it runs first) made tau2 fall back to a data directory that
# does not exist, and the task table silently held none of our task ids.
# Default to the modelscope snapshot when it is installed; any other setup
# is left exactly as it was.
_MODELSCOPE_SNAPSHOT = os.path.expanduser(
    "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
)
if "TAU2_DATA_DIR" not in os.environ and os.path.isdir(_MODELSCOPE_SNAPSHOT):
    os.environ["TAU2_DATA_DIR"] = _MODELSCOPE_SNAPSHOT

try:
    import tau2.utils.llm_utils as _tau2_llm_utils
except ImportError:  # pragma: no cover
    _tau2_llm_utils = None  # type: ignore[assignment]


def _tool_fallback_generate(
    original_generate: Any,
    model: str,
    messages: Any,
    tools: Any = None,
    tool_choice: str | None = None,
    call_name: str | None = None,
    **kwargs: Any,
) -> Any:
    """Wrap tau2's ``generate`` for gateway compatibility.

    1. **NL-assertion judge calls** (``call_name`` containing
       ``nl_assertion``) take the robust judge path in
       :mod:`benchmarks.tau3bench.judge`: thinking disabled, ample output
       budget, tolerant parsing, completeness checks, retries, and a
       failure registry — never a silent ``{"results": []}`` sentinel and
       never a silent 0.

    2. **Model remapping** for every other internal call (agent and
       user-simulator calls are unaffected — they already target our
       model): tau2 hard-codes OpenAI/Anthropic names for its internal
       evaluators; the gateway only serves ``SWAYBOT_MODEL``. See
       :func:`benchmarks.tau3bench.gateway.remap_model`.

    3. **Tool-calling fallback**: some OpenAI-compatible endpoints reject
       requests that set ``tools``/``tool_choice``; retry without tools
       instead of crashing the evaluation. See
       :func:`benchmarks.tau3bench.gateway.call_with_retries`, which also
       owns the transient-error / rate-limit retry loop.
    """
    from .gateway import call_with_retries, remap_model

    model = remap_model(model)

    if call_name and "nl_assertion" in str(call_name):
        from . import judge as _judge

        return _judge.judge_generate(
            original_generate,
            model,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            call_name=call_name,
            **kwargs,
        )

    message, exc = call_with_retries(
        original_generate,
        model,
        messages,
        tools=tools,
        tool_choice=tool_choice,
        **kwargs,
    )
    if message is None and exc is not None:
        raise exc
    return message


if _tau2_llm_utils is not None:
    _original_generate = _tau2_llm_utils.generate

    def _wrapped_generate(*args: Any, **kwargs: Any) -> Any:
        return _tool_fallback_generate(_original_generate, *args, **kwargs)

    _tau2_llm_utils.generate = _wrapped_generate

    # tau2 modules that import ``generate`` directly into their own namespace
    # captured the original function object.  Patch any already-loaded tau2
    # modules so the fallback applies everywhere (user simulator, agents, ...).
    import sys

    for _mod_name, _mod in list(sys.modules.items()):
        if _mod_name.startswith("tau2.") and getattr(_mod, "generate", None) is _original_generate:
            setattr(_mod, "generate", _wrapped_generate)

    # Replace the NL-assertion evaluator with the robust judge path
    # (``benchmarks.tau3bench.judge``): the gateway model's raw replies are
    # often markdown-fenced JSON that tau2's plain ``json.loads`` cannot
    # parse (diagnosed 2026-12-24: 12/20 raw judge replies fenced). tau2's
    # original method is kept in ``_orig_eval`` for prompt-pinning tests.
    # Belt-and-suspenders: if even the judge module raises unexpectedly, the
    # wrapper records a judge failure and returns ``met=False`` checks —
    # genuine pydantic instances, because ``RewardInfo`` validates the
    # ``nl_assertions`` field against the real ``NLAssertionCheck`` class.
    try:
        from tau2.evaluator import evaluator_nl_assertions as _nl_mod

        from . import judge as _judge

        _orig_eval = _nl_mod.NLAssertionsEvaluator.evaluate_nl_assertions
        from tau2.data_model.simulation import NLAssertionCheck as _NLAC

        def _safe_eval_nl(cls, trajectory, nl_assertions):  # type: ignore[no-untyped-def]
            # Bound as a classmethod: tau2 calls ``cls.evaluate_nl_assertions(...)``
            # on both NL evaluators, so ``cls`` arrives as the first argument.
            try:
                return _judge.evaluate_nl_assertions(
                    trajectory, nl_assertions, original_generate=_original_generate
                )
            except Exception as exc:  # noqa: BLE001
                _judge.record_judge_failure(
                    reason=f"judge raised {type(exc).__name__}: {exc}"[:300]
                )
                return [
                    _NLAC(
                        nl_assertion=a,
                        met=False,
                        justification=f"judge failed: {type(exc).__name__}",
                    )
                    for a in nl_assertions
                ]

        _nl_mod.NLAssertionsEvaluator.evaluate_nl_assertions = classmethod(  # type: ignore[attr-defined]
            _safe_eval_nl
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Local sentence-transformer embedding fallback for banking_knowledge.
#
# tau2's banking_knowledge domain defaults to an OpenAI text-embedding model
# for dense retrieval.  That fails when no OpenAI key is available.  We swap
# the OpenAI embedder for a locally cached sentence-transformer model so the
# evaluation can run offline against the remote chat endpoint.
# ---------------------------------------------------------------------------

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from tau2.knowledge import embedders as _tau2_embedders
    from tau2.knowledge.embedders import openai_embedder as _tau2_openai_embedder
except Exception:  # pragma: no cover
    _tau2_embedders = None  # type: ignore[assignment]
    _tau2_openai_embedder = None  # type: ignore[assignment]


class _LocalSentenceTransformerEmbedder:
    """Drop-in replacement for tau2's OpenAIEmbedder using a local model."""

    _model: "SentenceTransformer | None" = None

    def __init__(self, model: str | None = None, **_kwargs: Any) -> None:
        # tau2 passes OpenAI model names such as ``text-embedding-3-large``.
        # If the supplied name looks like an OpenAI model, fall back to a local
        # sentence-transformer model selected by the environment variable.
        default_name = os.environ.get(
            "SENTENCE_TRANSFORMERS_MODEL",
            "paraphrase-multilingual-mpnet-base-v2",
        )
        if model and "text-embedding" not in model.lower():
            self._model_name = model
        else:
            self._model_name = default_name

    def _load(self) -> "SentenceTransformer":
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, texts: list[str]) -> "np.ndarray":
        if not texts:
            raise ValueError("No text to embed.")
        model = self._load()
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)
        return embeddings

    def get_name(self) -> str:
        return f"local_sentence_transformer_{self._model_name}"


if _tau2_openai_embedder is not None:
    _tau2_openai_embedder.OpenAIEmbedder = _LocalSentenceTransformerEmbedder
if _tau2_embedders is not None:
    _tau2_embedders.OpenAIEmbedder = _LocalSentenceTransformerEmbedder
