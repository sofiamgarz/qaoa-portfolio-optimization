# Classical vs. Quantum (QAOA) Portfolio Optimization

An empirical, mathematically grounded comparison of classical portfolio optimization (**Markowitz Mean-Variance**, **Rockafellar–Uryasev Min-CVaR LP**, **Exact Enumeration**, and **Greedy + 2-Opt**) against **QUBO-to-Ising QAOA** implemented in **Qiskit 2.x**.

## Problem Formulation

### Continuous Baselines
- **Markowitz Mean-Variance:** $\min_{w \ge 0,\; \mathbf{1}^T w = 1} q \, w^T \Sigma w - \mu^T w$ solved via SLSQP.
- **Min-CVaR Linear Program (95% Expected Shortfall):** Rockafellar–Uryasev formulation solved via SciPy HiGHS on fat-tailed Student-$t$ factor return distributions.

### Discrete Cardinality-Constrained QUBO & Ising Mapping
Selecting $B$ out of $N$ assets maps to the quadratic unconstrained binary optimization objective:

$$E(x) = q \, x^T \Sigma x - \mu^T x + A\left(\sum_{i=1}^{N} x_i - B\right)^2, \qquad x \in \{0,1\}^N$$

Substituting $x_i = \frac{1 - Z_i}{2}$ yields an exact Ising Hamiltonian $H_C = c_0 I + \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j$ verified to $<10^{-10}$ across all $2^N$ computational basis states (`tests/test_qubo_ising.py`).

## Scaling Benchmark Results (Qiskit 2.6, Transpiled to `['rz', 'sx', 'x', 'cx']`)

| $N$ (Qubits) | $B$ | Exact Obj | 2-Opt Gap | QAOA ($p=1$) Gap | QAOA ($p=2$) Gap | CX Gates ($p=1 / p=2$) | Circuit Depth ($p=1 / p=2$) | Feasibility ($p=2$) | Exact vs. QAOA ($p=2$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 2 | -0.32347 | 0.00000 | 0.00000 | 0.00000 | 12 / 24 | 23 / 40 | 53.8% | 0.10 ms vs 306 ms |
| 6 | 3 | -0.39707 | 0.00000 | 0.00000 | 0.45306 | 30 / 60 | 35 / 58 | 89.8% | 0.37 ms vs 458 ms |
| 8 | 4 | 0.62637 | 0.00000 | 0.01928 | 0.01928 | 56 / 112 | 47 / 76 | 58.1% | 1.13 ms vs 675 ms |
| 10 | 5 | 1.26634 | 0.00000 | 0.00000 | 0.84888 | 90 / 180 | 59 / 94 | 53.6% | 4.25 ms vs 1244 ms |

![Markowitz Frontier vs Min-CVaR](figures/efficient_frontier_cvar.png)
![QAOA Gate & Runtime Scaling](figures/qaoa_scaling_benchmark.png)

## Why Classical Solvers Currently Outperform QAOA Here
1. **Dense $O(p N^2)$ Two-Qubit Coupling Overhead:** Because both the covariance matrix $\Sigma$ and the cardinality penalty $(\sum x_i - B)^2$ are dense, each QAOA layer requires $N(N-1)$ CNOT (`cx`) gates (180 CNOTs at just $N=10, p=2$) *before* routing onto limited-connectivity hardware topologies.
2. **Non-Convex Parameter Landscape:** Increasing depth from $p=1$ to $p=2$ expands expressibility in theory, but derivative-free classical optimizers (COBYLA) readily get trapped in local minima without warm-starting or analytical gradients (visible at $N=6$ and $N=10$).
3. **Penalty-Induced Infeasibility:** Soft quadratic penalties leak $10\text{--}46\%$ probability mass outside the $\sum x_i = B$ subspace; symmetry-preserving XY mixers avoid leakage at the cost of deeper mixer circuits.
4. **Path Forward:** Practical advantage requires sparse/factor-decomposed covariance models, warm-start QAOA initialized from continuous convex relaxations, and fault-tolerant low-error two-qubit gates.

## Run Locally

```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python benchmarks/run_scaling_study.py
```
