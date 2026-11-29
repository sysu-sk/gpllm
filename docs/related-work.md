# Related work

Four threads matter here: how a candidate factor is represented and evaluated, how symbolic search is
kept from overfitting, how the search is made affordable, and what language models add. This note is
the long form of §2 of the paper.

---

## 1 · Representations and operator systems

Koza's original formulation is a tree of primitives and terminals, evolved by crossover and mutation
[koza1992; poli2008]. For alpha mining the terminals are market fields and the primitives are
operators, so the choice of operator set decides the function class the search can reach.

| source | operator range | what it adds |
|---|---|---|
| `gplearn` defaults [gplearn] | arithmetic, trigonometric, comparison | general symbolic regression, no market semantics |
| Huatai [huatai2019] | basic + time-series + cross-sectional + custom | business-specific primitives registerable at runtime |
| Huatai CTA | TA-Lib indicators rewritten as operators | technical indicators become composable |
| Factor Zoo II | extended time-series set | extrema, quantiles, slopes as single nodes |
| style operators | momentum / volatility / value / earnings / quality / growth | fixed tree skeletons as priors |
| fundamental operators | income statement, balance sheet | earnings, growth, quality, valuation blocks |
| Kaiyuan [kaiyuan] | cross-sectional, time-series, combined, logical | logical operators express qualitative states |

Two open-source implementations dominate practice: `gplearn` for a scikit-learn-style API with the
four standard operators [gplearn], and DEAP for a lower-level evolutionary framework where individual
and fitness types are user-defined [deap].

**Anatomy of an expression.** Whatever the front end, the object is a binary tree — `add(mul(x0, x1),
rank(x2))` — with an equivalent postfix form `x0 x1 mul x2 rank add`. The postfix form is what this
repository stores and manipulates; see [engineering](engineering.md) for why.

---

## 2 · Fitness functions

The literature converges on a small set of scalar objectives, each with a known blind spot.

| fitness | definition | strength | weakness |
|---|---|---|---|
| RankIC | cross-sectional rank correlation with forward return | robust to outliers | blind to tails and magnitude |
| factor return | slope of the cross-sectional regression | interpretable as a pricing error | sensitive to collinearity |
| long–short spread | top decile minus bottom decile | tradeable by construction | noisy at small `N` |
| Sharpe of the spread | mean over volatility | risk-adjusted | window-dependent |
| bi-objective | return minus max drawdown | controls tail risk | needs a multi-objective solver |

Guotai Junan's survey of fitness choices [guotai2017] is the most complete practitioner summary.
Two refinements recur: replacing linear correlation with **mutual information** to capture nonlinear
dependence, and making the objective **two-dimensional** (return, drawdown) so that a single scalar
does not hide the trade-off.

The choice in this work — RankIC with penalties — follows from a property that is easy to miss:
RankIC is invariant to any strictly monotone transform of the factor. The search therefore does not
waste budget multiplying by positive constants or taking logs. The price is insensitivity to tails,
which is why decile spreads are reported alongside.

---

## 3 · Controlling bloat and overfitting

Four families of remedies, in increasing order of cost:

**Split and stop.** Train on one segment, watch another, stop when validation stops improving. Nearly
free, costs sample.

**Size control.** Cap depth or node count; penalise size in the fitness; use *size-fair* crossover, in
which a donor subtree may not exceed the host it replaces. The last is the only one that removes the
ratchet rather than merely slowing it [kim2008; long2022].

**Multi-objective search.** Treat size or correlation as a second objective and keep a Pareto front,
typically with NSGA-II style non-dominated sorting plus crowding distance [branke2009]. Cost: several
times the evaluations.

**Correlation governance.** Penalise the maximum or median correlation with the existing library;
orthogonalise against it and keep the residual; or sort by fitness, compute block correlations and
drop whole blocks. This is the only family that improves the *effective* dimension of a library
rather than the quality of single expressions.

| remedy | mechanism | cost |
|---|---|---|
| train/validation split | early stop | loses sample |
| depth and node cap | hard constraint | may exclude useful deep structure |
| size-fair crossover | donor ≤ host | slower assembly of deep trees |
| complexity penalty | term in fitness | one more coefficient |
| multi-objective / NSGA-II | non-dominated sort + crowding | ×N evaluations |
| correlation penalty / orthogonalisation | penalty on library correlation | needs a maintained library |
| block correlation pruning | sort, then drop blocks | block granularity is arbitrary |

---

## 4 · Making the search affordable

![search strategies](../assets/fig8_strategies.png)

**Beam search.** Keep the top `k` candidates per generation and expand only those; trades width for
depth.

**Family competition and crowding.** Let a child replace its parent only if it is fitter; among
similar individuals, keep the fitter one. Both maintain *effective* diversity rather than headcount.

**Warm start and hierarchy.** Initialise from a previous run, or search shallow first and use the
survivors as seeds for deeper trees. AutoAlpha is the clearest example of the hierarchical idea: it
screens low-depth "root genes" and expands only those [autoalpha].

**Operator-level tweaks.** Two-point crossover, adaptive crossover rates, and hybridisation with PSO,
fuzzy time series, LSTM, feed-forward networks or SVMs. These help on specific data but usually cost
interpretability.

**Compute.** Parallel evaluation and GPU batching reduce wall-clock; they do not reduce the number of
evaluations, so they compose with the ideas above rather than replacing them.

**Hierarchical reinforcement learning.** A high-level policy assigns weights to fields, a low-level
policy composes operators, reward is RankIC, and transfer learning carries the high-level policy
across regimes. This turns search into policy learning: sample-hungry, and weaker on interpretability
than a symbolic expression.

---

## 5 · Language models in finance

Domain-pre-trained models (BloombergGPT, FinGPT) improve financial text understanding
[bloomberggpt; fingpt]; retrieval augmentation reduces factual drift and provides traceable evidence
[zhang2024]; structured rubrics plus multiple-sample voting turn a subjective judgement into a
repeated measurement [llmjudge]. Numerical reasoning over filings is benchmarked in FinQA [finqa].

What is missing is the *coupling*: almost all work uses the model to score outputs, not to constrain
the search that produced them. This repository is built around that distinction.

---

## 6 · Portfolio construction

Mean–variance optimisation [markowitz1952] is the reference point, and its empirical failure is as
well documented as its theory: with `N/T` non-trivial, the sample covariance is systematically
stretched and the optimiser loads on estimation error. Ledoit–Wolf shrinkage provides an analytic
intensity for the bias–variance trade-off [lw2003; lw2004]. On the alpha side, Grinold–Kahn separates
signal from risk [grinold2000], and Chinese evidence supports IC/ICIR-weighted composites over equal
weights [zhang2021; wang2020], with regime dependence [liu2022; chen2023]. DeMiguel et al. show how
hard `1/N` is to beat [demiguel2009] — a result this repository's own allocation table reproduces.

---

## 7 · Gap

| work | search | semantic review | correlation control | allocation |
|---|---|---|---|---|
| GP baseline [koza1992] | standard GP | — | — | — |
| AutoAlpha [autoalpha] | hierarchical GP | — | post-hoc de-duplication | — |
| multi-objective GP [branke2009] | NSGA-II | — | crowding | — |
| LLM-as-judge [llmjudge] | evaluation only | general model | — | — |
| **this work** | GP + feedback | domain rubric + retrieval | penalty + constraint | LW-MVO |

Three gaps follow, and they are the ones the paper addresses: search and review are not connected;
interpretability is post-hoc rather than a search constraint; and evaluation protocols differ enough
that "method A beats method B" rarely survives replication.
