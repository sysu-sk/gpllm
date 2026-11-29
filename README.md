# GP-LLM

**Interpretable alpha factor mining: genetic programming proposes expressions, a language model reviews them, and the review feeds back into the search.**

![framework](assets/fig1_framework.png)

`Python 3.10+` · `MIT` · research prototype · no data vendor required

---

## Why this exists

Three problems show up as soon as you mine factors with genetic programming:

1. **Priors.** Hand-written factors can only encode what the researcher already believes.
2. **Bloat.** Symbolic search drifts toward expressions that fit the sample and explain nothing.
3. **Duplication.** A library of 120 factors often carries about a dozen independent bets, and nobody can say which is which.

Most pipelines treat the last two as a post-processing problem: generate a thousand expressions, filter them, hope. GP-LLM moves the filter inside the loop. The review of a candidate becomes a **constraint on the next generation** rather than a verdict at the end.

---

## How it works

### 1 · Search — genetic programming over postfix token strings

A candidate is a list of tokens in reverse Polish notation, which makes crossover and mutation slice operations instead of tree walks. Fitness combines predictive power with two penalties:

```
fitness = |RankIC|  −  λ₁ · |f|  −  λ₂ · ρ(f, library)
```

`|f|` is the number of nodes; `ρ` is the largest absolute correlation between the candidate and anything already accepted. This single term is what turns the library from a pile of near-duplicates into a set of distinct bets.

![loop](assets/fig2_loop.png)

### 2 · Review — a rubric, not a vibe

Every surviving expression is verbalised (`mul(neg(x1), rank(x2))` → "short-term reversal, cross-sectionally ranked, interacted with volume") and scored by a language model on five dimensions:

| dimension | question it answers |
|---|---|
| economic logic | is there a reason this should be priced? |
| data snooping | does it lean on a constant fitted to this sample? |
| complexity | would an analyst be able to state it in one sentence? |
| novelty | is it distinguishable from what is already in the library? |
| robustness | does it degrade gracefully under noise? |

Three samples per expression, median taken. The prompt is in [`src/gpllm/review.py`](src/gpllm/review.py) and requires every reason to cite a fragment of the expression — no "it is well known that…".

> **This repository ships without an LLM dependency.** `heuristic_review` implements the same schema deterministically so that tests and the demo run offline. Pass your own client to `llm_review` to get real scores; nothing downstream changes.

### 3 · Allocation — shrinkage before optimisation

IC-weighted composite signal, then a constrained mean–variance solve on a Ledoit–Wolf covariance. In the companion study, shrinkage cut the covariance condition number from effectively singular to 451 on a 250-asset universe.

---

## Results (controlled simulation)

The evaluation panel is **synthetic by construction**: a known nonlinear factor is implanted, so
*recovery* can be measured instead of assumed. Its test |RankIC| is 0.1182 — the ceiling of the task.

| configuration | train \|IC\| | test \|IC\| | nodes | recovery | lib. corr |
|---|---|---|---|---|
| GP-Base | 0.0992 | 0.0934 | 13.7 | 0.62 | 0.27 |
| GP-Pars (complexity only) | 0.0985 | 0.0949 | 3.3 | 0.68 | 0.24 |
| GP-Pars + size-fair | 0.0956 | 0.0898 | 3.0 | 0.53 | 0.27 |
| **GP-LLM (full)** | **0.1172** | **0.1122** | **3.7** | **0.75** | **0.24** |
| random search | 0.1045 | 0.0978 | 11.0 | 0.50 | — |

Three things the table says that the headline number does not:

- **Parsimony is nearly free.** The complexity penalty takes 13.7 nodes to 3.3 for +0.0015 test IC.
- **Size-fair alone hurts** (0.0898, recovery 0.53). It pays off only inside the full loop, where the
  review keeps useful structures alive long enough to be assembled.
- **Recovery is the honest metric.** The full system recovers 0.75 of the implanted factor's
  cross-sectional structure; random search reaches 0.50 with three times the nodes.

![results](assets/fig4_results.png)

Decile spreads are monotone from −12.9 bp (D1) to +26.3 bp (D10), a long–short of **61.0 bp/day**
before costs; |RankIC| decays from 0.061 at `h = 1` to 0.011 at `h = 20`, a half-life of about one
week. That decay, not the headline IC, sets the rebalancing frequency.

![decile](assets/fig5_decile.png)

**What these numbers are not.** They come from a controlled panel with an implanted signal and no
trading costs. They say that the search recovers real structure with fewer nodes and less
duplication. They do **not** say the resulting strategy is investable. The live protocol (universe,
splits, cost model) is specified in [docs/experiments.md](docs/experiments.md) and has not been
executed here.

### The portfolio result is a negative one

Shrinkage cut the covariance condition number from `~10^18` to **451** (`δ = 0.376`), and the two
optimisers still produced identical performance: Sharpe 7.25 (sample Σ) versus 7.23 (LW Σ), against
13.58 for equal weight. With an 8% cap the solution sits on the constraint boundary, so the
covariance estimate stops mattering — and both variants collapse effective holdings from 75 to 15.8.
This reproduces DeMiguel et al.: when `μ` is estimated, the optimiser amplifies its error. Shrinkage
buys a stable risk decomposition, not a better Sharpe.

---

## Documentation

| note | what is in it |
|---|---|
| [docs/method.md](docs/method.md) | fitness, operators, review protocol, allocation maths, complexity |
| [docs/experiments.md](docs/experiments.md) | panel, splits, ablation, decile, decay, hyperparameters, threats |
| [docs/related-work.md](docs/related-work.md) | operator systems, fitness choices, bloat control, efficiency, LLM literature |
| [docs/engineering.md](docs/engineering.md) | RPN representation, size-fair crossover, numerical guards, speed, tests |

![review](assets/fig6_review.png)

The review gate sits *after* the statistical screen and feeds back through the correlation penalty
rather than through the fitness function — see [docs/method.md §4](docs/method.md).

![protocol](assets/fig7_protocol.png)

---

## Operators

![operators](assets/fig3_operators.png)

The reference implementation ships a deliberately small set — `add sub mul div neg abs log rank` —
so that the whole engine can be read in one sitting. That is enough to recover an interaction
(`mul(x1, x2)`) and a trend (`x0`) in the demo, and it keeps the fitness function auditable.

The extended operator set used in the paper (time-series `ts_mean / ts_std / ts_delta`,
cross-sectional `zscore`, logical `gt / lt / if`) lives in §5.3 of the companion paper and is
the first item on the roadmap. Adding one is a two-line change: put it in `OPS` with its arity
and a numpy callable.

## Quickstart

```bash
git clone https://github.com/<your-handle>/gpllm.git
cd gpllm
pip install -r requirements.txt
python examples/run_demo.py --population 60 --generations 15
```

The demo builds a synthetic panel, runs two searches (with and without the review bonus), prints the recovered expressions, the decile spread, and an out-of-sample allocation check:

```
panel: 24,000 rows | 120 dates | 200 names
GP-base  → rank(x0)            test |IC| 0.0169
GP-LLM   → neg(mul(x2, x1))    test |IC| 0.0599
decile spread D10-D1: +46.9 bp/day
allocation: shrinkage brings cond(S) from 179 back to 163; Sharpe 0.84 (MVO) vs 0.90 (equal weight)
```

Run the tests:

```bash
pytest -q
```

Rebuild every figure in the README:

```bash
python assets/make_figures.py
```

---

## Repository layout

```
gpllm/
├── src/gpllm/
│   ├── engine.py      # RPN trees, genetic operators, RankIC fitness
│   ├── review.py      # rubric, prompt builder, offline stand-in, LLM hook
│   ├── portfolio.py   # Ledoit–Wolf shrinkage, projected-gradient MVO
│   └── data.py        # synthetic panel with an implanted factor
├── examples/run_demo.py
├── docs/              # method, experiments, related work, engineering notes
├── assets/            # figures + the script that draws them
├── references.bib     # 27 entries, the literature this builds on
└── tests/
```

---

## Design notes

- **The review is a gate, not a scorer.** Its scores never enter the fitness function directly; what enters is a correlation penalty derived from *which* candidates were accepted. This keeps the search's objective statistical and the reviewer's role structural.
- **Size-fair crossover.** A donor subtree may not exceed the host subtree it replaces. Empirically this is what stops the "big tree grafted onto small tree" ratchet; the trade-off is slightly slower assembly of deep structures.
- **No data dependency.** The demo runs on a generated panel so the repository is reproducible by anyone, on any machine, in seconds.
- **Nothing is hidden behind a service.** Every score the demo prints can be recomputed from the code in this repository.

---

## Roadmap

- [ ] plug a hosted LLM into `llm_review` and cache scores by expression hash
- [ ] NSGA-II variant over (|IC|, size, correlation) instead of scalarisation
- [ ] real A-share protocol from the paper (§6.1), with point-in-time universe
- [ ] parquet loader for panels that outgrow memory

---

## References

The bibliography behind everything above — operator systems, fitness choices, bloat control,
LLM-as-judge, shrinkage and the 1/N result — is in [`references.bib`](references.bib), 27 entries in
BibTeX. Inline citations in the docs use the same keys.

## Citation

```bibtex
@misc{gpllm2026,
  title  = {GP-LLM: Interpretable Alpha Factor Mining with a Language-Model Review Gate},
  author = {<your name>},
  year   = {2026},
  note   = {Working paper},
  url    = {https://github.com/<your-handle>/gpllm}
}
```

## Acknowledgements

The operator taxonomy and several engineering details follow the sell-side research literature on genetic-programming factor mining (Huatai, Guotai Junan, Kaiyuan) and the survey article *Genetic Programming for Automated Alpha Mining*, which first motivated the review-gate design. Errors are mine.

## License

MIT — see [LICENSE](LICENSE).
