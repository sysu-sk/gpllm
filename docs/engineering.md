# Engineering notes

What was hard to get right, and what the code does about it.

---

## 1 · Postfix token lists instead of trees

The first implementation used node objects with parent pointers. Crossover needed parent fix-ups,
mutation needed to invalidate cached subtree sizes, and the code was 3× longer for no gain. The
rewrite stores `['x1', 'neg', 'x2', 'rank', 'mul']` and treats operators as a stack machine.

The awkward part is finding subtree boundaries, because in postfix an operator sits **after** its
children. The rule that works:

```python
def subtree_spans(tokens):
    stack, spans = [], []
    for i, t in enumerate(tokens):
        if t in OPS:
            kids = [stack.pop() for _ in range(OPS[t][0])]
            span = (min(k[0] for k in kids), i + 1)
        else:
            span = (i, i + 1)
        stack.append(span)
        spans.append(span)
    return spans
```

Returning **all** spans, not one, is deliberate: crossover then samples from a list of valid
subtrees and can never splice a fragment. An earlier version scanned forward with a counter and
produced pieces like `['div']` on its own — 53% invalid children, caught by a fuzz test that ran
9,000 random operations and asserted `evaluate()` returned a single value.

**Lesson.** If a representation can produce invalid states, fuzz it before writing the optimiser.

---

## 2 · Size-fair crossover

```python
hosts = [(s, e) for s, e in subtree_spans(b.tokens) if (e - s) <= (ea - sa)]
pool = hosts if (size_fair and hosts) else subtree_spans(b.tokens)
```

Two details:

- The donor is sampled **from the valid pool**, not sampled then retried. Retrying biases the
  distribution toward small subtrees and starves the search of structure.
- If no subtree fits (host is a single leaf), the pool falls back to all subtrees. Returning `None`
  there makes the loop thrashed at small sizes.

---

## 3 · Numerical guards

| hazard | guard |
|---|---|
| division by ~0 | `a / where(|b| < 1e-6, nan, b)` — NaN rather than inf |
| `log` of near-zero | `log(|a| + 1e-6)` |
| overflow in `mul` chains | values are standardised upstream; `np.errstate(all="ignore")` |
| constant blow-up | constants drawn from `N(0,1)` and rounded to 3 decimals |

Invalid values propagate as NaN, and `rank_ic` drops them per date rather than dropping the whole
expression — a factor that is undefined for 2% of names is still usable.

---

## 4 · Speed

`evaluate()` is one numpy op per token over the flattened panel. At 120 dates × 200 names, a single
evaluation costs ~10 ms, so the demo's 1,200 evaluations finish in about five seconds.

`rank_ic` avoids `scipy`: it ranks within date, standardises the ranks, multiplies and averages with
`groupby`. That is Spearman's rho computed without a rank-correlation kernel, and it is roughly 5×
faster than calling `scipy.stats.spearmanr` per date.

A note on what is *not* optimised: the Python loop over tokens. It could be compiled, but a GP run is
dominated by the number of evaluations, not by the interpreter, and readability wins.

---

## 5 · The review module's honest limitation

`heuristic_review` is a structural stand-in, not a semantic judge. It scores complexity, constant
count and operator mix; it cannot tell whether an expression has an economic mechanism. The README
says so, the docstring says so, and the demo prints it in the risk field.

Two reasons for shipping it this way:

1. A repository that silently calls an API is not reproducible; a repository that pretends to have
   called one is worse.
2. The interface is the contribution. `llm_review(client=...)` takes any callable that maps a prompt
   to JSON, so the real thing is a five-line integration.

---

## 6 · Tests

Three tests, deliberately shallow but covering the contracts:

- `test_engine_evaluates_and_scores` — a random tree evaluates, prints, and a constant factor yields NaN IC.
- `test_review_schema` — the review returns exactly the five keys and a total in `[1, 5]`.
- `test_portfolio_constraints` — weights sum to one, respect the cap, stay non-negative.

Run with `pytest -q` (the `pyproject.toml` puts `src/` on the path).
