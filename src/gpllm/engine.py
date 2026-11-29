"""A compact genetic-programming engine over RPN token strings.

Expressions are lists of tokens. Leaves are field names (x0..x3) or constants;
internal nodes are operators with a fixed arity. Every individual is therefore
a flat list, which makes crossover and mutation slice operations rather than
tree walks.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
import pandas as pd

OPS: dict[str, tuple[int, Callable]] = {
    "add": (2, np.add),
    "sub": (2, np.subtract),
    "mul": (2, np.multiply),
    "div": (2, lambda a, b: a / np.where(np.abs(b) < 1e-6, np.nan, b)),
    "neg": (1, np.negative),
    "abs": (1, np.abs),
    "log": (1, lambda a: np.log(np.abs(a) + 1e-6)),
    "rank": (1, lambda a: a),          # cross-sectional rank, applied later
}
FIELDS = ("x0", "x1", "x2", "x3")


@dataclass
class Individual:
    tokens: list
    fitness: float = -np.inf
    ic: float = 0.0
    size: int = 0
    expr: str = ""

    def __post_init__(self):
        self.size = len(self.tokens)


def random_tree(rng: np.random.Generator, depth: int, max_depth: int) -> list:
    if depth >= max_depth or (depth > 0 and rng.random() < 0.3):
        return [rng.choice(FIELDS)] if rng.random() < 0.75 else [round(float(rng.normal(0, 1)), 3)]
    op = rng.choice(list(OPS))
    arity = OPS[op][0]
    out = []
    for _ in range(arity):                 # postfix: children first, operator last
        out += random_tree(rng, depth + 1, max_depth)
    out.append(op)
    return out


def to_expr(tokens: Sequence) -> str:
    stack = []
    for t in tokens:
        if isinstance(t, str) and t in OPS:
            arity = OPS[t][0]
            args = [stack.pop() for _ in range(arity)][::-1]
            stack.append(f"{t}({', '.join(args)})" if arity == 2 else f"{t}({args[0]})")
        else:
            stack.append(str(t))
    return stack[-1]


def evaluate(tokens: Sequence, panel: pd.DataFrame) -> np.ndarray:
    """Vectorised RPN evaluation over every row of the panel."""
    stack: list[np.ndarray] = []
    cols = {f: panel[f].to_numpy() for f in FIELDS}
    n = len(panel)
    for t in tokens:
        if isinstance(t, str) and t in OPS:
            arity, fn = OPS[t]
            args = [stack.pop() for _ in range(arity)][::-1]
            with np.errstate(all="ignore"):
                stack.append(fn(*args) if arity == 2 else fn(args[0]))
        elif isinstance(t, str):
            stack.append(cols[t])
        else:
            stack.append(np.full(n, float(t)))
    if len(stack) != 1:
        raise ValueError("malformed expression")
    out = stack[0]
    out = np.where(np.isfinite(out), out, np.nan)
    return out


def cross_sectional_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    s = pd.Series(values)
    return s.groupby(dates, sort=False).rank(pct=True).to_numpy()


def rank_ic(values: np.ndarray, fwd: np.ndarray, dates: np.ndarray) -> float:
    """Mean Spearman IC across dates; ranks are rebuilt inside each cross-section."""
    df = pd.DataFrame({"v": values, "r": fwd, "d": dates}).dropna()
    if df.empty:
        return float("nan")
    g = df.groupby("d", sort=False)
    rv = g["v"].rank()
    rr = g["r"].rank()
    gv = rv.groupby(df["d"], sort=False)
    gr = rr.groupby(df["d"], sort=False)
    zv = (rv - gv.transform("mean")) / gv.transform("std").replace(0.0, np.nan)
    zr = (rr - gr.transform("mean")) / gr.transform("std").replace(0.0, np.nan)
    ic = (zv * zr).groupby(df["d"], sort=False).mean()
    size = g["v"].size()
    ic = ic[size >= 20]
    return float(ic.mean()) if len(ic) else float("nan")


def subtree_spans(tokens: Sequence) -> list[tuple[int, int]]:
    """All (start, end) pairs of complete postfix sub-expressions, leaves included."""
    stack: list[tuple[int, int]] = []
    spans: list[tuple[int, int]] = []
    for i, t in enumerate(tokens):
        if isinstance(t, str) and t in OPS:
            arity = OPS[t][0]
            kids = [stack.pop() for _ in range(arity)]
            span = (min(k[0] for k in kids), i + 1)
        else:
            span = (i, i + 1)
        stack.append(span)
        spans.append(span)
    return spans


def crossover(a: Individual, b: Individual, rng: np.random.Generator, size_fair: bool = True):
    """Swap one subtree; with size_fair the donor cannot be larger than the host."""
    sa, ea = subtree_spans(a.tokens)[rng.integers(len(a.tokens))]
    hosts = [(s, e) for s, e in subtree_spans(b.tokens) if (e - s) <= (ea - sa)]
    pool = hosts if (size_fair and hosts) else subtree_spans(b.tokens)
    sb, eb = pool[rng.integers(len(pool))]
    return Individual(a.tokens[:sa] + b.tokens[sb:eb] + a.tokens[ea:])


def mutate(ind: Individual, rng: np.random.Generator, max_depth: int = 3):
    s, e = subtree_spans(ind.tokens)[rng.integers(len(ind.tokens))]
    return Individual(ind.tokens[:s] + random_tree(rng, 1, max_depth) + ind.tokens[e:])


def hoist(ind: Individual, rng: np.random.Generator):
    s, e = subtree_spans(ind.tokens)[rng.integers(len(ind.tokens))]
    return Individual(ind.tokens[s:e])
