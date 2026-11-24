from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import SparsePauliOp


@dataclass(frozen=True)
class IsingModel:
    """Ising Hamiltonian H = offset * I + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j."""

    n_qubits: int
    offset: float
    linear: np.ndarray         # shape (n,)
    quadratic: np.ndarray      # upper-triangular shape (n, n)
    hamiltonian: SparsePauliOp


def build_portfolio_qubo(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    budget: int,
    penalty: float,
) -> tuple[np.ndarray, float]:
    """Return symmetric QUBO matrix Q and constant c such that E(x) = x^T Q x + c.

    E(x) = q x^T Sigma x - mu^T x + A (sum_i x_i - B)^2
         = sum_i (q Sigma_ii - mu_i + A(1 - 2B)) x_i
           + sum_{i!=j} (q Sigma_ij + A) x_i x_j + A B^2
    """
    n = len(mu)
    q_mat = risk_aversion * cov.copy() + penalty * np.ones((n, n), dtype=np.float64)
    for i in range(n):
        q_mat[i, i] = risk_aversion * cov[i, i] - mu[i] + penalty * (1.0 - 2.0 * budget)
    constant = float(penalty * (budget**2))
    return q_mat, constant


def qubo_to_ising(q_mat: np.ndarray, constant: float = 0.0) -> IsingModel:
    """Convert x^T Q x + constant (x_i in {0, 1}) to Ising H(z) via x_i = (1 - z_i) / 2.

    Note Qiskit's little-endian bitstring ordering: qubit i corresponds to character (n - 1 - i)
    in Pauli strings so |x_{n-1}...x_0> has eigenvalue z_i = 1 - 2 x_i under Z_i.
    """
    n = q_mat.shape[0]
    q_sym = 0.5 * (q_mat + q_mat.T)

    offset = float(constant)
    linear = np.zeros(n, dtype=np.float64)
    quadratic = np.zeros((n, n), dtype=np.float64)

    # Diagonal terms: Q_ii * x_i = Q_ii * (1 - Z_i) / 2
    for i in range(n):
        offset += 0.5 * q_sym[i, i]
        linear[i] -= 0.5 * q_sym[i, i]

    # Off-diagonal terms: (Q_ij + Q_ji) x_i x_j = 2 Q_sym_ij * (1 - Z_i)(1 - Z_j) / 4
    for i in range(n):
        for j in range(i + 1, n):
            w = 2.0 * q_sym[i, j]
            offset += 0.25 * w
            linear[i] -= 0.25 * w
            linear[j] -= 0.25 * w
            quadratic[i, j] += 0.25 * w

    paulis: list[tuple[str, float]] = [("I" * n, offset)]
    for i in range(n):
        if abs(linear[i]) > 1e-14:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            paulis.append(("".join(chars), float(linear[i])))

    for i in range(n):
        for j in range(i + 1, n):
            if abs(quadratic[i, j]) > 1e-14:
                chars = ["I"] * n
                chars[n - 1 - i] = "Z"
                chars[n - 1 - j] = "Z"
                paulis.append(("".join(chars), float(quadratic[i, j])))

    hamiltonian = SparsePauliOp.from_list(paulis).simplify()
    return IsingModel(
        n_qubits=n,
        offset=offset,
        linear=linear,
        quadratic=quadratic,
        hamiltonian=hamiltonian,
    )
