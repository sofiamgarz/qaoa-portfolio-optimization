from __future__ import annotations

import math

import numpy as np

from qaoa_portfolio.classical import evaluate_discrete_objective
from qaoa_portfolio.data import generate_market_instance
from qaoa_portfolio.qubo import build_portfolio_qubo, qubo_to_ising


def test_exact_qubo_to_ising_equivalence_all_bitstrings() -> None:
    """Verify <x|H_C|x> == E_QUBO(x) for every single computational basis state."""
    mkt = generate_market_instance(n_assets=6, seed=7)
    q_aversion, budget, penalty = 1.5, 3, 2.0

    q_mat, const = build_portfolio_qubo(mkt.mu, mkt.cov, q_aversion, budget, penalty)
    ising = qubo_to_ising(q_mat, const)
    h_matrix = ising.hamiltonian.to_matrix()

    for mask in range(1 << 6):
        x = np.array([(mask >> i) & 1 for i in range(6)], dtype=np.int64)
        e_qubo = evaluate_discrete_objective(x, mkt.mu, mkt.cov, q_aversion, budget, penalty)
        e_ising = float(np.real(h_matrix[mask, mask]))
        assert math.isclose(e_qubo, e_ising, abs_tol=1e-10)
