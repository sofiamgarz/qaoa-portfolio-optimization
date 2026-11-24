from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from .classical import evaluate_discrete_objective
from .qubo import IsingModel


@dataclass(frozen=True)
class QaoaResult:
    p_layers: int
    best_bitstring: np.ndarray
    best_objective: float
    expected_energy: float
    feasibility_prob: float
    optimal_angles: np.ndarray
    transpiled_depth: int
    two_qubit_gates: int
    runtime_sec: float


def build_qaoa_circuit(ising: IsingModel, p_layers: int) -> QuantumCircuit:
    """Construct a parameterized p-layer QAOA circuit for an Ising cost Hamiltonian."""
    n = ising.n_qubits
    gammas = ParameterVector("gamma", p_layers)
    betas = ParameterVector("beta", p_layers)

    qc = QuantumCircuit(n)
    qc.h(range(n))

    for layer in range(p_layers):
        g = gammas[layer]
        b = betas[layer]

        # Cost unitary: exp(-i * gamma * H_C)
        for i in range(n):
            if abs(ising.linear[i]) > 1e-14:
                qc.rz(2.0 * ising.linear[i] * g, i)

        for i in range(n):
            for j in range(i + 1, n):
                if abs(ising.quadratic[i, j]) > 1e-14:
                    qc.rzz(2.0 * ising.quadratic[i, j] * g, i, j)

        # Standard transverse-field X mixer: exp(-i * beta * sum X_i)
        for i in range(n):
            qc.rx(2.0 * b, i)

    return qc


def _precompute_diagonal_energies(ising: IsingModel) -> np.ndarray:
    """Exact diagonal of H_C in the computational basis |x_{n-1}...x_0>."""
    n = ising.n_qubits
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    # z_i = 1 - 2 * bit_i
    z = np.empty((n, dim), dtype=np.float64)
    for i in range(n):
        z[i] = 1.0 - 2.0 * ((idx >> i) & 1)

    energies = np.full(dim, ising.offset, dtype=np.float64)
    for i in range(n):
        if abs(ising.linear[i]) > 1e-14:
            energies += ising.linear[i] * z[i]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(ising.quadratic[i, j]) > 1e-14:
                energies += ising.quadratic[i, j] * z[i] * z[j]
    return energies


def solve_qaoa(
    ising: IsingModel,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    budget: int,
    penalty: float,
    p_layers: int = 1,
    n_restarts: int = 4,
    seed: int = 42,
) -> QaoaResult:
    """Optimize QAOA variational parameters via exact statevector expectation + COBYLA."""
    t0 = time.perf_counter()
    n = ising.n_qubits
    qc = build_qaoa_circuit(ising, p_layers)
    diag_energies = _precompute_diagonal_energies(ising)
    rng = np.random.default_rng(seed)

    # Transpile once onto standard IBM-like basis gates to report realistic hardware cost
    bound_sample = qc.assign_parameters(np.ones(2 * p_layers) * 0.5)
    tqc = transpile(bound_sample, basis_gates=["rz", "sx", "x", "cx"], optimization_level=2)
    ops_count = tqc.count_ops()
    cx_count = int(ops_count.get("cx", 0))
    depth = int(tqc.depth())

    def energy_fn(theta: np.ndarray) -> float:
        bound = qc.assign_parameters(theta)
        probs = np.abs(Statevector.from_instruction(bound).data) ** 2
        return float(np.dot(probs, diag_energies))

    best_theta = np.zeros(2 * p_layers)
    best_exp_energy = float("inf")

    for r in range(n_restarts):
        if r == 0:
            # Linear adiabatic ramp heuristic initialization
            g_init = np.linspace(0.2, 0.8, p_layers)
            b_init = np.linspace(0.6, 0.2, p_layers)
            x0 = np.concatenate([b_init, g_init])
        else:
            x0 = rng.uniform(0.0, np.pi, size=2 * p_layers)

        res = minimize(
            energy_fn,
            x0,
            method="COBYLA",
            options={"maxiter": 120, "rhobeg": 0.4},
        )
        if res.fun < best_exp_energy:
            best_exp_energy = float(res.fun)
            best_theta = res.x.copy()

    final_probs = np.abs(Statevector.from_instruction(qc.assign_parameters(best_theta)).data) ** 2

    # Compute feasibility probability and best sampled/probable feasible bitstring
    feasible_prob = 0.0
    best_feasible_mask = -1
    best_feasible_prob = -1.0
    for mask in range(1 << n):
        if mask.bit_count() == budget:
            p_m = float(final_probs[mask])
            feasible_prob += p_m
            if p_m > best_feasible_prob:
                best_feasible_prob = p_m
                best_feasible_mask = mask

    chosen_mask = best_feasible_mask if best_feasible_mask >= 0 else int(np.argmax(final_probs))
    best_x = np.array([(chosen_mask >> i) & 1 for i in range(n)], dtype=np.int64)
    best_obj = evaluate_discrete_objective(best_x, mu, cov, risk_aversion, budget, penalty)

    return QaoaResult(
        p_layers=p_layers,
        best_bitstring=best_x,
        best_objective=best_obj,
        expected_energy=best_exp_energy,
        feasibility_prob=feasible_prob,
        optimal_angles=best_theta,
        transpiled_depth=depth,
        two_qubit_gates=cx_count,
        runtime_sec=time.perf_counter() - t0,
    )
