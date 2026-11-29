# Method

This note documents the method as it is implemented in `src/gpllm/`, and points out where the
reference code is a *reduced* version of the system described in the paper.

---

## 1 · Problem statement

Given a panel of `N` stocks over `T` dates and a set of fields `X ∈ R^(T×N×d)`, find expressions
`f` that maximise the cross-sectional rank correlation between `f(X)` and the forward return
`r_{t+1}`, subject to three constraints: the expression must be short enough to state, it must not
duplicate what the library already contains, and it must survive a semantic review.

Formally, with `IC(f) = (1/T) Σ_t ρ_s(f_t, r_{t+1})`,

```
max_f   |IC(f)|  −  λ₁·|f|  −  λ₂·max_{g ∈ L} |ρ(f, g)|
```

where `|f|` is the node count, `L` is the accepted library, and `ρ` is the pooled correlation of
the two standardised factor panels. In the paper `λ₁ = 0.004`, `λ₂ = 0.010`.

The absolute value is deliberate: a factor with `IC = −0.04` is as useful as one with `+0.04`
once the sign is oriented at allocation time (see `decile_table` in `examples/run_demo.py`).

---

## 2 · Representation

A candidate is a **postfix token list**, not an object tree.

```
mul(neg(x1), rank(x2))   →   ['x1', 'neg', 'x2', 'rank', 'mul']
```

Three consequences, all of which matter for the implementation:

1. **Crossover is a slice.** No pointer surgery, no parent fix-ups, no recursion.
2. **Evaluation is a stack machine.** One pass over tokens, one numpy array per token.
3. **Validity is checkable in O(n).** Running the counter `+1` for a leaf and `−(arity−1)` for an
   operator must end at exactly `1` and must never go negative.

The cost of a single evaluation is `O(|f| · T · N)`, dominated by the numpy operations, not by the
interpreter.

---

## 3 · Genetic operators

| operator | implementation | note |
|---|---|---|
| tournament selection | `k = 7` draws, best fitness wins | cheap, keeps pressure moderate |
| subtree crossover | swap one subtree between two parents | **size-fair**: donor ≤ host |
| subtree mutation | replace one subtree with a random tree, depth ≤ 3 | main source of new structure |
| hoist | replace the whole individual by one of its subtrees | the only shrinking operator |

**Why size-fair matters.** Without it, crossover has a ratchet: a large donor grafted onto a small
host yields a child larger than both parents, and the population's mean size grows monotonically
even when fitness does not. Restricting the donor to `≤ host` size removes the ratchet while
keeping every subtree reachable — the paper proves this as Proposition 1 (irreducibility).

In code, the donor pool is filtered rather than retried:

```python
hosts = [(s, e) for s, e in subtree_spans(b.tokens) if (e - s) <= (ea - sa)]
```

---

## 4 · Review gate

The review is applied **after** the statistical screen, only to candidates that already enter the
top of the population. It has four stages:

1. **Verbalise** the expression into one sentence without jargon.
2. **Retrieve** the operator glossary entry for each operator and the closest literature snippet.
3. **Score** five dimensions on a 1–5 scale, three independent samples, median per dimension.
4. **Return** a verdict plus the reasons, each of which must cite a fragment of the expression.

The five dimensions and what each is meant to catch:

| dimension | failure it detects |
|---|---|
| economic logic | expressions that fit but have no mechanism |
| data snooping | constants tuned to this sample; look-ahead in disguise |
| complexity | formulas an analyst cannot restate |
| novelty | near-duplicates of library members |
| robustness | knife-edge behaviour, e.g. `log` of a near-zero denominator |

**How the verdict enters the search.** The score is *not* added to the fitness function. Instead,
the set of accepted expressions defines what the next generation is penalised for: accepted
candidates increase the correlation penalty `λ₂·ρ(f, L)`. This keeps the objective statistical and
the reviewer structural — the review changes *where* the search looks, not *what* it maximises.

A failure mode worth stating: a reviewer that rewards the presence of words like "reversal" will
be gamed by expressions that merely contain a reversal operator. The defence used here is that the
reasons must quote the expression, and the median of three samples must agree.

---

## 5 · Allocation

Signal: `s_i = Σ_k w_k · z_k,i` with `w_k ∝ ICIR_k`, renormalised. Portfolio:

```
max_w  μ'w − (γ/2) w'Σw     s.t.  1'w = 1,  0 ≤ w_i ≤ cap
```

`Σ` is the Ledoit–Wolf shrinkage of the sample covariance towards `m·I`, with

```
δ = min(1, b²/d²),   m = tr(S)/N
Σ_LW = δ·m·I + (1−δ)·S
```

In the paper's allocation experiment `δ = 0.376` and the condition number falls from `~10^18`
(effectively singular: 250 assets, 230 days) to `451`.

The solver is a projected gradient with an exact simplex-and-box projection (bisection on the
multiplier), 3,000 iterations, step `1/(γ·λ_max)`. It is slower than a QP but every line is
auditable, which matters when the point of the exercise is to know *why* a weight is what it is.

---

## 6 · Complexity

One generation costs `O(P · |f| · T · N)` for evaluation plus `O(P log P)` for sorting, with `P`
the population size. The review adds `O(M · 3)` model calls where `M` is the number of candidates
that reach the gate — typically one or two per generation, not `P`.

That asymmetry is the reason the design is affordable: the expensive, semantic step runs on
candidates, not on the population.
