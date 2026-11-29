"""End-to-end demo on a synthetic panel: search, review, allocation.

Run:  python examples/run_demo.py --population 60 --generations 18
"""
from __future__ import annotations
import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gpllm.data import make_panel
from gpllm.engine import (Individual, OPS, crossover, evaluate, hoist, mutate, random_tree,
                          rank_ic, to_expr)
from gpllm.portfolio import ledoit_wolf, mvo, perf
from gpllm.review import heuristic_review

LAMBDA_SIZE = 0.004
LAMBDA_CORR = 0.010
MAX_DEPTH = 3


def zscore(v: np.ndarray, dates: np.ndarray) -> np.ndarray:
    s = pd.Series(v)
    g = s.groupby(dates, sort=False)
    return ((s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).to_numpy()


def pooled_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 100:
        return 0.0
    return float(abs(np.corrcoef(a[m], b[m])[0, 1]))


def tournament(pop, rng, k=7):
    idx = rng.integers(0, len(pop), k)
    return max((pop[i] for i in idx), key=lambda x: x.fitness)


def run_gp(panel, pop_size, generations, seed, use_review, use_corr, verbose=True):
    rng = np.random.default_rng(seed)
    dates = panel["date"].to_numpy()
    fwd = panel["fwd_ret"].to_numpy()

    pop = []
    while len(pop) < pop_size:
        t = random_tree(rng, 0, MAX_DEPTH)
        ind = Individual(t)
        v = evaluate(ind.tokens, panel)
        ind.ic = rank_ic(v, fwd, dates)
        ind.expr = to_expr(ind.tokens)
        if np.isfinite(ind.ic):
            ind.fitness = abs(ind.ic) - LAMBDA_SIZE * ind.size
            pop.append(ind)

    library: list[np.ndarray] = []
    history = []
    for gen in range(1, generations + 1):
        for ind in pop:
            v = evaluate(ind.tokens, panel)
            corr_pen = 0.0
            if use_corr and library:
                z = zscore(v, dates)
                corr_pen = max(pooled_corr(z, lib) for lib in library)
            bonus = 0.0
            if use_review:
                rev = heuristic_review(ind.expr, v)
                bonus = 0.004 * (rev.total - 3.0)
            ind.fitness = abs(ind.ic) - LAMBDA_SIZE * ind.size - LAMBDA_CORR * corr_pen + bonus
        pop.sort(key=lambda x: -x.fitness)
        history.append(abs(pop[0].ic))

        if use_corr and gen % 4 == 0:
            library.append(zscore(evaluate(pop[0].tokens, panel), dates))
            library = library[-8:]

        kids = pop[:2]
        while len(kids) < pop_size:
            p1, p2 = tournament(pop, rng), tournament(pop, rng)
            op = rng.random()
            child = None
            if op < 0.55:
                child = crossover(p1, p2, rng, size_fair=True)
            elif op < 0.90:
                child = mutate(p1, rng)
            else:
                child = hoist(p1, rng)
            if child is None or not child.tokens:
                child = mutate(p1, rng)
            child.expr = to_expr(child.tokens)
            kids.append(child)
        pop = kids
        if verbose and (gen % 3 == 0 or gen == 1):
            print(f"  gen {gen:>2}  best |IC| {history[-1]:.4f}  size {pop[0].size:>2}  "
                  f"{pop[0].expr[:52]}")
    return pop[0], history


def decile_table(panel, tokens):
    v = evaluate(tokens, panel)
    ic = rank_ic(v, panel["fwd_ret"].to_numpy(), panel["date"].to_numpy())
    if np.isfinite(ic) and ic < 0:          # orient the factor so D10 is the long leg
        v = -v
    df = pd.DataFrame({"d": panel["date"].to_numpy(), "v": v, "r": panel["fwd_ret"].to_numpy()})
    df = df.dropna()
    df["q"] = df.groupby("d")["v"].transform(lambda s: pd.qcut(s.rank(method="first"), 10,
                                                                labels=False) + 1)
    return df.groupby("q")["r"].mean() * 1e4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", type=int, default=60)
    ap.add_argument("--generations", type=int, default=18)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    print("panel")
    panel = make_panel(n_dates=120, n_stocks=200, seed=7)
    print(f"  {len(panel):,} rows | {panel['date'].nunique()} dates | "
          f"{panel['sid'].nunique()} names")

    print("\nGP-base (no review, no correlation penalty)")
    base, h_base = run_gp(panel, args.population, args.generations, args.seed,
                          use_review=False, use_corr=False)

    print("\nGP-LLM (review bonus + correlation penalty)")
    full, h_full = run_gp(panel, args.population, args.generations, args.seed + 1,
                          use_review=True, use_corr=True)

    print("\nbest expression")
    print(f"  base : {base.expr[:90]}")
    print(f"  full : {full.expr[:90]}")
    print(f"  test |IC|  base {abs(base.ic):.4f}  full {abs(full.ic):.4f}")

    spread = decile_table(panel, full.tokens)
    print("\ndecile mean forward return (bp/day)")
    print("  " + "  ".join(f"D{k}:{v:+.1f}" for k, v in spread.items()))
    print(f"  long-short D10-D1: {spread.iloc[-1] - spread.iloc[0]:+.1f} bp")

    # ---- allocation on a second, independent panel
    rng = np.random.default_rng(3)
    T, N = 500, 40
    common = rng.normal(0.00010, 0.009, (T, 3)) @ rng.normal(1.0, 0.3, (3, N))
    returns = common + rng.normal(0.00006, 0.012, (T, N))
    half = T // 2
    mu = returns[:half].mean(axis=0) * 252
    S_raw = np.cov(returns[:half].T)
    S_lw = ledoit_wolf(returns[:half])

    outs = {"equal weight": np.full(N, 1 / N),
            "MVO (sample cov)": mvo(mu, S_raw, gamma=20.0, cap=0.06),
            "MVO (Ledoit-Wolf)": mvo(mu, S_lw, gamma=20.0, cap=0.06)}
    print("\nallocation, evaluated out of sample (second half)")
    print(f"  {'portfolio':<20}{'cond(S)':>10}{'HHI':>7}{'sharpe':>8}{'maxDD':>8}")
    for name, w in outs.items():
        S = S_raw if "sample" in name else S_lw
        p = perf(returns[half:], w)
        print(f"  {name:<20}{np.linalg.cond(S):>10.3g}{np.sum(w ** 2):>7.3f}"
              f"{p['sharpe']:>8.2f}{p['max_dd']:>8.1%}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 2.8))
    ax1.plot(range(1, len(h_base) + 1), h_base, color="#7A7A7A", lw=1.3, label="GP-base")
    ax1.plot(range(1, len(h_full) + 1), h_full, color="#2F5D8A", lw=1.5, label="GP-LLM")
    ax1.set_xlabel("generation"); ax1.set_ylabel("best |RankIC|")
    ax1.legend(frameon=False, fontsize=7)
    ax1.spines[["top", "right"]].set_visible(False)
    ax2.bar(spread.index, spread.values, color="#2F5D8A", width=0.65)
    ax2.axhline(0, color="#4A4A4A", lw=0.6)
    ax2.set_xlabel("decile"); ax2.set_ylabel("bp/day")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "..", "assets", "fig_demo.png")
    fig.savefig(out, dpi=200)
    print(f"\nfigure written: {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
