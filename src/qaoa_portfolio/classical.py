from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize


@dataclass(frozen=True)
class ContinuousPortfolio:
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe: float
    cvar_95: float


@dataclass(frozen=True)
class DiscreteSolution:
    bitstring: np.ndarray  # binary vector x in {0,1}^n
    objective: float
    feasible: bool
    selected_count: int


def compute_empirical_cvar(
    returns: np.ndarray, weights: np.ndarray, alpha: float = 0.95
) -> float:
    """Compute annualized empirical Conditional Value-at-Risk (expected shortfall of losses)."""
    losses = -(returns @ weights)
    var = float(np.quantile(losses, alpha))
    tail = losses[losses >= var]
    daily_cvar = float(np.mean(tail)) if len(tail) > 0 else var
    return daily_cvar * np.sqrt(252.0)


def solve_markowitz(
    mu: np.ndarray,
    cov: np.ndarray,
    returns: np.ndarray,
    risk_aversion: float = 2.0,
) -> ContinuousPortfolio:
    """Solve continuous long-only Markowitz mean-variance: min q * w^T Sigma w - mu^T w."""
    n = len(mu)
    w0 = np.full(n, 1.0 / n)

    def obj(w: np.ndarray) -> float:
        return float(risk_aversion * (w @ cov @ w) - mu @ w)

    def jac(w: np.ndarray) -> np.ndarray:
        return 2.0 * risk_aversion * (cov @ w) - mu

    res = minimize(
        obj,
        w0,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w = np.clip(res.x, 0.0, 1.0)
    w /= np.sum(w)
    exp_ret = float(mu @ w)
    vol = float(np.sqrt(w @ cov @ w))
    cvar = compute_empirical_cvar(returns, w)
    return ContinuousPortfolio(
        weights=w,
        expected_return=exp_ret,
        volatility=vol,
        sharpe=exp_ret / max(vol, 1e-12),
        cvar_95=cvar,
    )


def solve_min_cvar_lp(
    returns: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    alpha: float = 0.95,
    min_expected_return: float | None = None,
) -> ContinuousPortfolio:
    """Rockafellar-Uryasev linear program for long-only Conditional Value-at-Risk minimization.

    Variables: [w_1..w_n, zeta, u_1..u_T]
    Minimize: zeta + (1 / ((1 - alpha) * T)) * sum_t u_t
    Subject to: u_t >= -r_t^T w - zeta, u_t >= 0, sum w_i = 1, w_i >= 0.
    """
    t_len, n = returns.shape
    c = np.zeros(n + 1 + t_len, dtype=np.float64)
    c[n] = 1.0
    c[n + 1 :] = 1.0 / ((1.0 - alpha) * t_len)

    # Inequality: -r_t^T w - zeta - u_t <= 0
    a_ub = np.zeros((t_len + (1 if min_expected_return is not None else 0), n + 1 + t_len))
    b_ub = np.zeros(a_ub.shape[0])
    a_ub[:t_len, :n] = -returns
    a_ub[:t_len, n] = -1.0
    a_ub[:t_len, n + 1 :] = -np.eye(t_len)

    if min_expected_return is not None:
        a_ub[t_len, :n] = -mu
        b_ub[t_len] = -min_expected_return

    a_eq = np.zeros((1, n + 1 + t_len))
    a_eq[0, :n] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, 1.0)] * n + [(None, None)] + [(0.0, None)] * t_len
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"CVaR LP failed: {res.message}")

    w = np.clip(res.x[:n], 0.0, 1.0)
    w /= np.sum(w)
    exp_ret = float(mu @ w)
    vol = float(np.sqrt(w @ cov @ w))
    cvar = compute_empirical_cvar(returns, w, alpha=alpha)
    return ContinuousPortfolio(
        weights=w,
        expected_return=exp_ret,
        volatility=vol,
        sharpe=exp_ret / max(vol, 1e-12),
        cvar_95=cvar,
    )


def evaluate_discrete_objective(
    x: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    budget: int,
    penalty: float,
) -> float:
    """Evaluate penalized discrete QUBO objective: q x^T Sigma x - mu^T x + A (sum x - B)^2."""
    xf = x.astype(np.float64)
    return float(
        risk_aversion * (xf @ cov @ xf)
        - mu @ xf
        + penalty * ((np.sum(xf) - budget) ** 2)
    )


def solve_exact_discrete(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    budget: int,
    penalty: float,
) -> DiscreteSolution:
    """Exact exhaustive enumeration over all 2^n binary portfolios (feasible ground truth)."""
    n = len(mu)
    if n > 20:
        raise ValueError("Exact enumeration is restricted to n <= 20 assets.")

    best_x: np.ndarray | None = None
    best_val = float("inf")

    for mask in range(1 << n):
        x = np.array([(mask >> i) & 1 for i in range(n)], dtype=np.int64)
        val = evaluate_discrete_objective(x, mu, cov, risk_aversion, budget, penalty)
        if val < best_val:
            best_val = val
            best_x = x

    assert best_x is not None
    selected = int(np.sum(best_x))
    return DiscreteSolution(
        bitstring=best_x,
        objective=best_val,
        feasible=(selected == budget),
        selected_count=selected,
    )


def solve_greedy_2opt_discrete(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    budget: int,
    penalty: float,
) -> DiscreteSolution:
    """Fast classical greedy construction + 1-swap (2-opt) local search preserving cardinality B."""
    n = len(mu)
    x = np.zeros(n, dtype=np.int64)

    # Greedily add B assets with lowest marginal penalized objective
    for _ in range(budget):
        best_i = -1
        best_val = float("inf")
        for i in range(n):
            if x[i] == 0:
                x[i] = 1
                val = float(risk_aversion * (x @ cov @ x) - mu @ x)
                if val < best_val:
                    best_val = val
                    best_i = i
                x[i] = 0
        if best_i >= 0:
            x[best_i] = 1

    # 1-for-1 swap local search
    improved = True
    cur_obj = evaluate_discrete_objective(x, mu, cov, risk_aversion, budget, penalty)
    while improved:
        improved = False
        ones = np.where(x == 1)[0]
        zeros = np.where(x == 0)[0]
        for i in ones:
            for j in zeros:
                x[i] = 0
                x[j] = 1
                cand = evaluate_discrete_objective(x, mu, cov, risk_aversion, budget, penalty)
                if cand < cur_obj - 1e-12:
                    cur_obj = cand
                    improved = True
                    break
                x[i] = 1
                x[j] = 0
            if improved:
                break

    selected = int(np.sum(x))
    return DiscreteSolution(
        bitstring=x,
        objective=cur_obj,
        feasible=(selected == budget),
        selected_count=selected,
    )
