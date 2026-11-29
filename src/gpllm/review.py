"""Semantic review of a candidate expression.

The published system asks a language model to score five dimensions and takes a
majority over three samples. Shipping a working LLM dependency in a repository
that people clone is a bad idea, so this module exposes two things:

* ``RUBRIC`` and ``build_prompt`` — the exact prompt used in the paper;
* ``heuristic_review`` — a deterministic stand-in with the same output schema,
  used by the demo and the tests.

Pass your own ``client`` to ``llm_review`` to get real scores; the schema is
unchanged, so everything downstream keeps working.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Callable
import numpy as np

DIMENSIONS = ("economic_logic", "data_snooping", "complexity", "novelty", "robustness")

RUBRIC = """You are reviewing a candidate equity factor written as an expression.

Expression: {expr}
Operator glossary (excerpt): {glossary}
Comparable findings from the literature: {context}

Score each dimension from 1 (bad) to 5 (good). Reply with JSON only:
{{"score": {{"economic_logic": int, "data_snooping": int, "complexity": int,
            "novelty": int, "robustness": int}},
  "reason": {{"economic_logic": str, "data_snooping": str, "complexity": str,
             "novelty": str, "robustness": str}},
  "risk": str}}

Rules: every reason must cite a fragment of the expression or a retrieved
source; do not use phrases such as "it is well known"."""


@dataclass
class Review:
    score: dict
    reason: dict
    risk: str
    total: float

    def as_dict(self) -> dict:
        return asdict(self)


def build_prompt(expr: str, glossary: str = "", context: str = "") -> str:
    return RUBRIC.format(expr=expr, glossary=glossary or "n/a", context=context or "n/a")


def heuristic_review(expr: str, values: np.ndarray | None = None) -> Review:
    """Deterministic stand-in: scores structure, not meaning.

    It is deliberately conservative: complexity and data-snooping penalties are
    driven by the expression itself, while novelty is proxied by the operator
    mix. Nothing here should be read as an economic judgement.
    """
    tokens = [t for t in expr.replace("(", " ").replace(")", " ").replace(",", " ").split() if t]
    n_ops = sum(1 for t in tokens if t in
                {"add", "sub", "mul", "div", "neg", "abs", "log", "rank"})
    has_div = "div" in tokens
    has_log = "log" in tokens
    depth = expr.count("(")
    consts = [t for t in tokens if t.replace(".", "").replace("-", "").isdigit()]

    complexity = int(np.clip(6 - n_ops / 3, 1, 5))
    snooping = int(np.clip(5 - (len(consts) > 2) - (has_log and has_div), 1, 5))
    logic = 3 if "rank" in tokens else 2
    novelty = int(np.clip(2 + (has_div or has_log) + ("rank" in tokens), 1, 5))
    robustness = int(np.clip(5 - (depth > 8) - (has_log and has_div), 1, 5))

    if values is not None:
        finite = np.isfinite(values).mean()
        if finite < 0.95:
            robustness = max(1, robustness - 1)

    score = dict(zip(DIMENSIONS, [logic, snooping, complexity, novelty, robustness]))
    reason = {
        "economic_logic": "operators imply a price/volume contrast" if "rank" in tokens
                          else "no normalisation, level effects may dominate",
        "data_snooping": "constant count %d" % len(consts),
        "complexity": "%d operators, nesting depth %d" % (n_ops, depth),
        "novelty": "operator mix includes %s" % ("ratio" if has_div else "differences"),
        "robustness": "finite-value ratio checked" if values is not None else "not evaluated",
    }
    total = float(np.mean(list(score.values())))
    return Review(score=score, reason=reason, risk="heuristic review; not a substitute for an LLM",
                  total=total)


def llm_review(expr: str, client: Callable[[str], str], samples: int = 3,
               glossary: str = "", context: str = "") -> Review:
    """Median over ``samples`` calls; ``client`` maps a prompt to a JSON string."""
    import json
    med = {k: [] for k in DIMENSIONS}
    reasons, risks = {}, []
    for _ in range(samples):
        raw = client(build_prompt(expr, glossary, context))
        payload = json.loads(raw)
        for k in DIMENSIONS:
            med[k].append(float(payload["score"][k]))
        reasons = payload.get("reason", reasons)
        risks.append(payload.get("risk", ""))
    score = {k: int(np.median(v)) for k, v in med.items()}
    return Review(score=score, reason=reasons, risk="; ".join(filter(None, risks))[:200],
                  total=float(np.mean(list(score.values()))))
