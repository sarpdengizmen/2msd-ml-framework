"""
Constraint-envelope check: with v_max = 1.5 m/s, what's the max EE world position
reachable via resonance pumping? Compare against d* = 0.85.

The hand-tuned analysis says peak |ṗ| ≈ A·ω·(1 + Q·m2·ω²/k1). Solving for the max
A under v_max gives an EE peak that maxes out well below 0.85 — confirming the
problem is infeasible at v_max = 1.5.

Sweep:  k2 in [100, 5000], at ω = ω_low(k2), with A = max feasible per v_max.
Plot the *predicted* and *simulated* peak EE world position vs k2.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dynamics import SignalParams, SystemParams, coupled_modes
from src.simulator import rollout


def main():
    m1, k1, zeta1, m2 = 15.0, 1000.0, 0.05, 10.0
    Q = 1.0 / (2.0 * zeta1)
    d_star = 0.85

    k2_grid = np.linspace(100, 5000, 12)
    v_max_values = [1.5, 3.0, 5.0]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.axhline(d_star, color="r", linestyle=":", alpha=0.6, label=f"d* = {d_star}")
    ax.axhline(0.7, color="gray", linestyle=":", alpha=0.5, label="d_max (no pumping) = 0.7")

    # x2 boundary limits A ≤ d_max/2 fundamentally; impedance lag means we need
    # headroom. Sweep a few A_factor values and report the *feasible* peak EE.
    def best_feasible_peak(sys_p, omega_low, v_max, n_cycles_options=(2.25, 3.25)):
        coupling = 1.0 + (Q * m2 * omega_low ** 2) / k1
        A_v_cap = v_max / (omega_low * coupling) * 0.8
        period = 2 * np.pi / omega_low
        best = 0.0
        for A_factor in (0.7, 0.85):
            A = min(A_v_cap, (0.7 / 2) * A_factor)
            A = float(np.clip(A, 0.02, 0.35))
            for n_cycles in n_cycles_options:
                t_h = n_cycles * period
                if t_h < 1.0 or t_h > 8.0:
                    continue
                T = min(t_h + 0.5 * period, 12.0)
                for phi in (0.0, np.pi/4):
                    sig = SignalParams(A=A, omega=omega_low, phi=phi,
                                       t_h=t_h, t_r=0.2, T=T)
                    res = rollout(sys_p, sig, d_star, fast=True)
                    if res.feasible and float(np.max(res.p)) > best:
                        best = float(np.max(res.p))
        return best

    for v_max in v_max_values:
        ee_peaks = []
        for k2 in k2_grid:
            omega_low, _ = coupled_modes(m1, m2, k1, k2)
            sys_p = SystemParams(m1=m1, k1=k1, zeta1=zeta1, k2=float(k2))
            ee_peaks.append(best_feasible_peak(sys_p, omega_low, v_max))
        ax.plot(k2_grid, ee_peaks, marker="o", label=f"v_max = {v_max} m/s")

    ax.set_xlabel("k2 (N/m)")
    ax.set_ylabel("max FEASIBLE p(t) reached during rollout (m)")
    ax.set_title(
        "Max FEASIBLE EE world position via resonance pumping vs k2, for several v_max\n"
        "Curve below d* = target physically unreachable under that v_max + x2 boundary"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "02d_constraint_envelope.png")
    plt.savefig(out_path, dpi=120)
    print(f"Plot saved to {out_path}")

    print("\nMax FEASIBLE EE position at each v_max (across k2 sweep):")
    for v_max in v_max_values:
        ee_peaks = []
        for k2 in k2_grid:
            omega_low, _ = coupled_modes(m1, m2, k1, k2)
            sys_p = SystemParams(m1=m1, k1=k1, zeta1=zeta1, k2=float(k2))
            ee_peaks.append(best_feasible_peak(sys_p, omega_low, v_max))
        i_best = int(np.argmax(ee_peaks))
        print(f"  v_max = {v_max}: max p_peak across k2 = {ee_peaks[i_best]:.3f} (at k2 = {k2_grid[i_best]:.0f})")


if __name__ == "__main__":
    main()
