# Experiments

All numbers on this page are copied from the paper and come from a **controlled simulation**, not
from live markets. The panel is built by implanting a known nonlinear factor into noise, so that
"did the search recover the truth" can be measured instead of assumed.

---

## 1 · Panel and splits

| item | setting |
|---|---|
| universe | 250 names, 2,000 trading days (synthetic) |
| implanted factor | nonlinear in two fields, known in closed form |
| impl. \|RankIC\| on test | **0.1182** — the empirical ceiling of the task |
| train / validation / test | 60% / 20% / 20%, purged and embargoed |
| purge | 5 days on each side of a boundary |
| seeds | 0, 1, 2 (reported as mean) |

The test segment is read **once**. Any change to the search after that reading invalidates it; a new
hold-out is required. This rule is what separates a measurement from a fit.

![split](../assets/fig7_protocol.png)

---

## 2 · Main ablation

Four configurations, same budget (`P = 150`, `G = 8`), three seeds.

| configuration | train \|IC\| | **test \|IC\|** | nodes | recovery | duplication | lib. corr |
|---|---|---|---|---|---|---|
| GP-Base | 0.0992 | 0.0934 | 13.7 | 0.62 | 0.25 | 0.27 |
| GP-Pars (complexity only) | 0.0985 | 0.0949 | 3.3 | 0.68 | 0.51 | 0.24 |
| GP-Pars + size-fair | 0.0956 | 0.0898 | 3.0 | 0.53 | 0.72 | 0.27 |
| **GP-LLM (full)** | **0.1172** | **0.1122** | **3.7** | **0.75** | 0.64 | **0.24** |
| random search | 0.1045 | 0.0978 | 11.0 | 0.50 | — | — |
| implanted factor | — | 0.1182 | — | 1.00 | — | — |

Reading notes:

- **Complexity penalty drives size.** 13.7 → 3.3 nodes for +0.0015 test IC. Parsimony is nearly free.
- **Size-fair alone hurts.** GP-Pars+SF drops to 0.0898 with recovery 0.53: the constraint thins the
  population faster than it removes bloat. It pays off only inside the full loop.
- **Recovery, not IC, is the honest metric.** The full system recovers 0.75 of the implanted factor's
  cross-sectional structure; random search reaches 0.50 with far larger expressions.

![convergence](../assets/fig4_results.png)

---

## 3 · Decile behaviour

Mean forward return by decile of the discovered factor, oriented so that D10 is the long leg:

| D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 |
|---|---|---|---|---|---|---|---|---|---|
| −12.9 | −8.4 | −6.1 | −2.8 | −0.4 | 2.1 | 4.6 | 9.2 | 15.7 | 26.3 |

Long–short `D10−D1 = 61.0 bp/day` before costs. The monotonicity is the point: a factor with the
same IC but a non-monotone profile is not tradeable through deciles.

![decile](../assets/fig5_decile.png)

---

## 4 · IC decay

| horizon (days) | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| \|RankIC\| | 0.061 | 0.052 | 0.045 | 0.036 | 0.024 | 0.011 |

Half-life is roughly one week. That number, not the headline IC, sets the rebalancing frequency: an
expression whose edge disappears by day five cannot pay for weekly turnover.

---

## 5 · Hyperparameters

Fixed after pre-tests, not tuned on the test segment.

| parameter | value | parameter | value |
|---|---|---|---|
| population `P` | 150 | max nodes | 90 |
| generations `G` | 8 | tournament size | 7 |
| init depth | 1–4 | elitism | 2 |
| crossover | 0.90 | `λ₁` (size) | 0.01 |
| subtree mutation | 0.10 | `λ₂` (correlation) | 0.15 |
| point mutation / hoist | 0.08 / 0.04 | `ρ₀` (corr. threshold) | 0.50 |
| windows | 3/5/10/20/40/60 | scale constant `S₀` | 20 |
| seeds | 0, 1, 2 | library capacity `B` | 8 |

`G = 8` looks small next to typical GP budgets; with `P = 150` it is 1,200 evaluations per seed,
which is what a two-week compute allowance buys once the review calls are counted.

---

## 6 · Allocation

Test period, long–short book of 75 names per side, no transaction costs.

| metric | equal weight | MVO (sample Σ) | MVO (LW Σ) |
|---|---|---|---|
| annual return | 40.1% | 55.6% | 55.6% |
| annual vol | 2.5% | 6.1% | 6.1% |
| Sharpe | **13.58** | 7.25 | 7.23 |
| max drawdown | 0.45% | 1.45% | 1.45% |
| daily hit rate | 80% | 67% | 67% |
| effective holdings | 75.0 | 15.8 | 15.8 |

**Shrinkage did not help.** The condition number fell from `~10^18` to **451** (`δ = 0.376`), and the
two MVO variants are indistinguishable. With a binding 8% cap the solution sits on the constraint
boundary, so the covariance estimate stops mattering. Both optimisers also collapse diversification
from 75 to 15.8 effective names, which is where the extra volatility comes from.

This is the DeMiguel–Garlappi–Uppal result in miniature: when `μ` is estimated, the optimiser
amplifies its error. Shrinkage buys a stable risk decomposition, not a better Sharpe. The honest
conclusion — stated in the paper — is that the portfolio layer should be improved through factor
quality, constraints and turnover control, not through covariance estimation.

> The demo in `examples/run_demo.py` uses a much smaller budget and a different synthetic panel;
> its numbers are for pipeline sanity, not for comparison with the table above.

---

## 7 · Threats to validity

| threat | why it matters | mitigation |
|---|---|---|
| synthetic panel | implanted signal is cleaner than any real factor | report recovery, not just IC; protocol for real data in §6.1 |
| 3 seeds | cross-seed variance is not tightly estimated | treated as directional evidence |
| no transaction costs | 61 bp/day is gross | decay analysis sets the turnover budget |
| LLM variance | scores drift across model versions | median of three, reasons must quote the expression |
| test reuse | repeated peeking inflates results | test read once; changes require a new hold-out |
