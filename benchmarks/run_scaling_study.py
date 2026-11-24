from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qaoa_portfolio.classical import (
    solve_exact_discrete,
    solve_greedy_2opt_discrete,
    solve_markowitz,
    solve_min_cvar_lp,
)
from qaoa_portfolio.data import generate_market_instance
from qaoa_portfolio.quantum_qaoa import solve_qaoa
from qaoa_portfolio.qubo import build_portfolio_qubo, qubo_to_ising


def main() -> None:
    fig_dir = Path(__file__).resolve().parents[1] / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 1. Continuous Frontier vs CVaR (N=10)
    mkt10 = generate_market_instance(n_assets=10, seed=42)
    gammas = np.geomspace(0.3, 25.0, 20)
    mv_pts = [solve_markowitz(mkt10.mu, mkt10.cov, mkt10.returns, float(g)) for g in gammas]
    cvar_pt = solve_min_cvar_lp(mkt10.returns, mkt10.mu, mkt10.cov, alpha=0.95)

    plt.figure(figsize=(7, 4.5))
    plt.plot(
        [p.volatility * 100 for p in mv_pts],
        [p.expected_return * 100 for p in mv_pts],
        "o-",
        label="Markowitz Efficient Frontier",
    )
    plt.scatter(
        [cvar_pt.volatility * 100],
        [cvar_pt.expected_return * 100],
        color="crimson",
        s=90,
        zorder=5,
        label=f"Min-CVaR LP (95% CVaR={cvar_pt.cvar_95 * 100:.1f}%)",
    )
    plt.xlabel("Annualized Volatility (%)")
    plt.ylabel("Expected Annual Return (%)")
    plt.title("Markowitz Frontier vs. Min-CVaR Portfolio (10 Fat-Tailed Assets)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "efficient_frontier_cvar.png", dpi=150)
    plt.close()

    # 2. Discrete Scaling Benchmark: Exact vs Greedy+2-Opt vs QAOA (p=1, p=2)
    sizes = [4, 6, 8, 10]
    cx_p1, cx_p2, t_exact_list, t_qaoa1_list, t_qaoa2_list = [], [], [], [], []

    print(
        "| N | B | Exact Obj | 2-Opt Gap | QAOA(p=1) Gap | QAOA(p=2) Gap | "
        "CX (p=1/p=2) | Depth (p=1/p=2) | Feas. Prob (p=2) | Time Exact vs QAOA(p=2) |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for n in sizes:
        b = n // 2
        mkt = generate_market_instance(n_assets=n, seed=100 + n)
        q_aversion, penalty = 1.5, 0.5
        q_mat, const = build_portfolio_qubo(mkt.mu, mkt.cov, q_aversion, b, penalty)
        ising = qubo_to_ising(q_mat, const)

        t0 = time.perf_counter()
        ex = solve_exact_discrete(mkt.mu, mkt.cov, q_aversion, b, penalty)
        t_ex = time.perf_counter() - t0

        h2 = solve_greedy_2opt_discrete(mkt.mu, mkt.cov, q_aversion, b, penalty)
        q1 = solve_qaoa(ising, mkt.mu, mkt.cov, q_aversion, b, penalty, p_layers=1, n_restarts=3)
        q2 = solve_qaoa(ising, mkt.mu, mkt.cov, q_aversion, b, penalty, p_layers=2, n_restarts=3)

        cx_p1.append(q1.two_qubit_gates)
        cx_p2.append(q2.two_qubit_gates)
        t_exact_list.append(t_ex * 1e3)
        t_qaoa1_list.append(q1.runtime_sec * 1e3)
        t_qaoa2_list.append(q2.runtime_sec * 1e3)

        print(
            f"| {n} | {b} | {ex.objective:.5f} | {h2.objective - ex.objective:.5f} | "
            f"{q1.best_objective - ex.objective:.5f} | {q2.best_objective - ex.objective:.5f} | "
            f"{q1.two_qubit_gates} / {q2.two_qubit_gates} | "
            f"{q1.transpiled_depth} / {q2.transpiled_depth} | "
            f"{q2.feasibility_prob * 100:.1f}% | "
            f"{t_ex * 1e3:.2f}ms vs {q2.runtime_sec * 1e3:.0f}ms |"
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(sizes, cx_p1, "o-", label="QAOA p=1")
    axes[0].plot(sizes, cx_p2, "s-", label="QAOA p=2")
    axes[0].set_title("Two-Qubit (CX) Gate Scaling O(p·N²)")
    axes[0].set_xlabel("Number of Assets (Qubits N)")
    axes[0].set_ylabel("Transpiled CX Gate Count")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].semilogy(sizes, t_exact_list, "o-", label="Exact Classical")
    axes[1].semilogy(sizes, t_qaoa1_list, "s-", label="QAOA Statevector (p=1)")
    axes[1].semilogy(sizes, t_qaoa2_list, "^-", label="QAOA Statevector (p=2)")
    axes[1].set_title("Wall-Clock Runtime (ms, log scale)")
    axes[1].set_xlabel("Number of Assets (N)")
    axes[1].set_ylabel("Runtime (ms)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "qaoa_scaling_benchmark.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
