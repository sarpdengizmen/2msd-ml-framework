"""
Modal omega scan: confirm where the *actual* coupled resonances live.

The current pipeline assumes ω_n = sqrt(k1/m1) is the base's natural frequency.
That's only true for the uncoupled base. The driven system is a 2-DOF oscillator
whose resonance peaks come from the eigenvalues of M^{-1} K. This script:

  1. Computes the two coupled modes analytically.
  2. Sweeps omega from below the lower mode to above the upper mode.
  3. For each omega, runs an open-loop rollout (high-A sinusoid, several cycles)
     and records peak |x1|, peak p, terminal p, terminal velocity, feasibility.
  4. Plots base amplitude vs omega, with vertical markers at ω_low, ω_high,
     and the uncoupled sqrt(k1/m1) for reference.
  5. Repeats the scan for a sweep of k2 values to show how the modes shift.

If the diagnosis is correct, peaks in |x1| will appear near ω_low / ω_high,
NOT near sqrt(k1/m1). Driving at sqrt(k1/m1) will sit in the anti-resonant
valley between modes.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dynamics import SignalParams, SystemParams
from src.simulator import rollout


def coupled_modes(m1: float, m2: float, k1: float, k2: float) -> tuple[float, float]:
    """Return (ω_low, ω_high) — undamped natural frequencies of the coupled 2-DOF system.

    Solve the generalized eigenproblem K v = ω² M v. K is symmetric and M is SPD,
    so eigenvalues are real and positive even though M^{-1} K is not symmetric.
    """
    from scipy.linalg import eigh

    M = np.diag([m1, m2])
    K = np.array([[k1 + k2, -k2], [-k2, k2]], dtype=float)
    eigs = eigh(K, M, eigvals_only=True)
    eigs = np.sort(eigs)
    return float(np.sqrt(eigs[0])), float(np.sqrt(eigs[1]))


def scan_one_k2(
    m1: float,
    k1: float,
    zeta1: float,
    k2: float,
    omegas: np.ndarray,
    d_star: float,
    A: float,
    n_cycles: int,
) -> dict:
    """Sweep omega with fixed A. t_h chosen as n_cycles of the swept omega so
    every run gets the same number of forcing cycles (fair comparison)."""
    sys_p = SystemParams(m1=m1, k1=k1, zeta1=zeta1, k2=k2)

    peak_x1 = np.zeros_like(omegas)
    peak_p = np.zeros_like(omegas)
    term_p = np.zeros_like(omegas)
    term_v = np.zeros_like(omegas)
    feasible = np.zeros_like(omegas, dtype=bool)

    for i, omega in enumerate(omegas):
        period = 2 * np.pi / omega
        t_h = n_cycles * period
        T = t_h + 2 * period  # let it settle for two more periods after hold
        sig = SignalParams(A=A, omega=float(omega), phi=0.0, t_h=t_h, t_r=0.5 * period, T=T)
        res = rollout(sys_p, sig, d_star)
        peak_x1[i] = np.max(np.abs(res.x1))
        peak_p[i] = np.max(res.p)
        term_p[i] = res.p[-1]
        term_v[i] = res.p_dot[-1]
        feasible[i] = res.feasible

    return {
        "k2": k2,
        "omegas": omegas,
        "peak_x1": peak_x1,
        "peak_p": peak_p,
        "term_p": term_p,
        "term_v": term_v,
        "feasible": feasible,
        "modes": coupled_modes(m1, sys_p.m2, k1, k2),
    }


def main():
    # Nominal system from the existing validation script
    m1 = 15.0
    k1 = 1000.0
    zeta1 = 0.05
    d_star = 0.85

    # Reference frequencies for plotting
    omega_uncoupled = np.sqrt(k1 / m1)  # what the current pipeline assumes

    # Sweep across a wide omega band so we see *both* coupled modes and the
    # anti-resonant valley between them. We'll be more aggressive at small A
    # to stay feasible; the goal here is to find resonance peaks, not to hit d*.
    omegas = np.linspace(2.0, 25.0, 80)
    A_scan = 0.05  # small enough that a_max ≈ A·ω² stays under 30-ish at upper mode
    n_cycles = 6  # plenty to build steady-state amplitude with ζ1 = 0.05 (Q=10)

    k2_values = [200.0, 1000.0, 3000.0, 5000.0]

    print(f"Uncoupled sqrt(k1/m1) = {omega_uncoupled:.3f} rad/s  (what the pipeline assumes)")
    print()
    print("Coupled modes for each k2:")
    for k2 in k2_values:
        wl, wh = coupled_modes(m1, 10.0, k1, k2)
        print(f"  k2 = {k2:6.0f}  →  ω_low = {wl:6.3f}  ω_high = {wh:6.3f}  rad/s")
    print()

    results = []
    for k2 in tqdm(k2_values, desc="k2 sweep"):
        results.append(
            scan_one_k2(
                m1=m1,
                k1=k1,
                zeta1=zeta1,
                k2=k2,
                omegas=omegas,
                d_star=d_star,
                A=A_scan,
                n_cycles=n_cycles,
            )
        )

    # ---- Plot ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    axes = axes.flatten()

    for ax, r in zip(axes, results):
        omegas = r["omegas"]
        wl, wh = r["modes"]

        ax.plot(omegas, r["peak_x1"], label="peak |x1|", color="C0")
        ax.plot(omegas, r["peak_p"], label="peak p (EE world)", color="C2", alpha=0.7)
        ax.axhline(0.5, color="k", linestyle=":", alpha=0.4, label="x_max = 0.5 m")
        ax.axhline(d_star, color="r", linestyle=":", alpha=0.4, label=f"d* = {d_star} m")

        ax.axvline(wl, color="C3", linestyle="--", alpha=0.9, label=f"ω_low = {wl:.2f}")
        ax.axvline(wh, color="C1", linestyle="--", alpha=0.9, label=f"ω_high = {wh:.2f}")
        ax.axvline(
            omega_uncoupled,
            color="gray",
            linestyle="-.",
            alpha=0.7,
            label=f"sqrt(k1/m1) = {omega_uncoupled:.2f}",
        )

        # Shade infeasible regions
        infeas = ~r["feasible"]
        if np.any(infeas):
            ax.fill_between(
                omegas, 0, np.max(r["peak_x1"]) * 1.05, where=infeas, color="red", alpha=0.08
            )

        ax.set_title(f"k2 = {r['k2']:.0f} N/m")
        ax.set_xlabel("ω (rad/s)")
        ax.set_ylabel("amplitude (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Modal omega scan (A = {A_scan} m, {n_cycles} cycles, ζ1 = {zeta1})\n"
        "Peaks should align with coupled modes (red/orange dashed), NOT with sqrt(k1/m1) (gray dash-dot)",
        fontsize=11,
    )
    fig.tight_layout()

    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "02b_modal_omega_scan.png")
    plt.savefig(out_path, dpi=120)
    print(f"\nPlot saved to {out_path}")

    # ---- Print where the actual peaks landed ----
    print("\nPeak-finding summary (where base actually resonates):")
    for r in results:
        omegas = r["omegas"]
        i_peak = int(np.argmax(r["peak_x1"]))
        wl, wh = r["modes"]
        print(
            f"  k2 = {r['k2']:6.0f}  argmax|x1| = {omegas[i_peak]:6.3f}  "
            f"(predicted ω_low = {wl:.3f}, ω_high = {wh:.3f})  "
            f"peak|x1| = {r['peak_x1'][i_peak]:.3f} m"
        )


if __name__ == "__main__":
    main()
