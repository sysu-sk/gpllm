import numpy as np
from gpllm.data import make_panel
from gpllm.engine import Individual, rank_ic, random_tree, to_expr
from gpllm.portfolio import ledoit_wolf, mvo
from gpllm.review import DIMENSIONS, heuristic_review


def test_engine_evaluates_and_scores():
    panel = make_panel(n_dates=20, n_stocks=60, seed=1)
    rng = np.random.default_rng(0)
    ind = Individual(random_tree(rng, 0, 2))
    expr = to_expr(ind.tokens)
    assert isinstance(expr, str) and expr
    ic = rank_ic(np.zeros(len(panel)), panel["fwd_ret"].to_numpy(), panel["date"].to_numpy())
    assert np.isnan(ic)


def test_review_schema():
    rev = heuristic_review("add(x1, mul(x2, x3))")
    assert set(rev.score) == set(DIMENSIONS)
    assert 1 <= rev.total <= 5


def test_portfolio_constraints():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, (200, 15))
    sigma = ledoit_wolf(x)
    w = mvo(x.mean(axis=0) * 252, sigma, gamma=6.0, cap=0.20)
    assert abs(w.sum() - 1.0) < 1e-6
    assert w.max() <= 0.20 + 1e-8
    assert np.all(w >= -1e-12)
