from __future__ import annotations

from qaoa_portfolio.classical import solve_exact_discrete
from qaoa_portfolio.data import generate_market_instance
from qaoa_portfolio.quantum_qaoa import solve_qaoa
from qaoa_portfolio.qubo import build_portfolio_qubo, qubo_to_ising


def test_qaoa_circuit_and_energy_bounds() -> None:
    mkt = generate_market_instance(n_assets=4, seed=42)
    q_aversion, budget, penalty = 1.5, 2, 1.0

    q_mat, const = build_portfolio_qubo(mkt.mu, mkt.cov, q_aversion, budget, penalty)
    ising = qubo_to_ising(q_mat, const)
    exact = solve_exact_discrete(mkt.mu, mkt.cov, q_aversion, budget, penalty)
    qaoa = solve_qaoa(
        ising, mkt.mu, mkt.cov, q_aversion, budget, penalty, p_layers=2, n_restarts=3, seed=42
    )

    assert qaoa.two_qubit_gates > 0
    assert qaoa.transpiled_depth > 0
    assert 0.0 < qaoa.feasibility_prob <= 1.0
    # Quantum variational energy cannot beat the exact ground-state eigenvalue
    assert qaoa.expected_energy >= exact.objective - 1e-9
    assert qaoa.best_objective >= exact.objective - 1e-9
