"""Accelerance FRF at all 8 parameter-space corners (warm-start verification).

Layout: 4 columns = (m1,k1) combos × 4 rows = (ζ=0.05 mag, ζ=0.05 phase, ζ=0.15 mag, ζ=0.15 phase)
Saves: fig_corner_accelerances.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dynamics import SystemParams
from src.identifier import (
    ExcitationSignal, simulate_id, compute_analytical_frf,
)

K2_ID = 5000.0
exc   = ExcitationSignal.build()

M1_VALS   = [10.0, 30.0]
K1_VALS   = [100.0, 1000.0]
ZETA_VALS = [0.05, 0.15]

# 4 (m1,k1) combos — columns of figure
mk_pairs = [(m1, k1) for m1 in M1_VALS for k1 in K1_VALS]

# Dense frequency grid for smooth analytical curves
f_dense = np.logspace(np.log10(0.05), np.log10(10.0), 600)

fig, axes = plt.subplots(4, 4, figsize=(22, 16), sharex=True)
fig.suptitle(
    'Accelerance FRF — Parameter Space Corners (warm-start, T_skip=1 s)',
    fontsize=13, y=1.01,
)

col_labels = [f'm1={m1:.0f} kg,  k1={k1:.0f} N/m' for m1, k1 in mk_pairs]
row_labels  = [
    'ζ=0.05   |H_acc| (dB)',
    'ζ=0.05   phase (°)',
    'ζ=0.15   |H_acc| (dB)',
    'ζ=0.15   phase (°)',
]

for col_idx, (m1, k1) in enumerate(mk_pairs):
    # Column header
    axes[0, col_idx].set_title(col_labels[col_idx], fontsize=9, pad=4)

    for row_group, zeta1 in enumerate(ZETA_VALS):
        row_mag   = row_group * 2      # 0 or 2
        row_phase = row_group * 2 + 1  # 1 or 3

        params = SystemParams(m1=m1, k1=k1, zeta1=zeta1, k2=K2_ID, m2=10.0, zeta2=0.707)

        # Simulate
        data = simulate_id(params, exc)
        omega_k = 2.0 * np.pi * exc.freqs

        x2_ref_ac = data['x2_ref'] - exc.d_max / 2
        X_x1ddot  = exc.dft_matrix @ data['x1_ddot']
        X_force   = exc.dft_matrix @ data['force_arm']
        HA_est    = X_x1ddot / X_force

        # Analytical
        ana_dense = compute_analytical_frf(params, f_dense)
        ana_bins  = compute_analytical_frf(params, exc.freqs)
        H_true    = ana_bins['H_acc_1dof']

        f_base = np.sqrt(k1 / m1) / (2 * np.pi)

        # ── Magnitude ──────────────────────────────────────────────────────────
        ax = axes[row_mag, col_idx]
        ax.semilogx(f_dense, 20 * np.log10(np.abs(ana_dense['H_acc_1dof']) + 1e-12),
                    'k--', lw=1.3, label='Analytical')
        ax.scatter(exc.freqs, 20 * np.log10(np.abs(HA_est) + 1e-12),
                   color='crimson', s=20, zorder=5, label='Simulated')
        ax.axvline(f_base, color='purple', ls=':', lw=1.0,
                   label=f'f_base={f_base:.2f} Hz')
        ax.set_ylabel('|H_acc| (dB)', fontsize=8)
        ax.grid(True, which='both', alpha=0.3)
        ax.set_ylim([-60, 40])
        if col_idx == 0:
            ax.text(-0.42, 0.5, row_labels[row_group * 2],
                    transform=ax.transAxes, rotation=90, va='center', fontsize=8)
        if col_idx == 0 and row_mag == 0:
            ax.legend(fontsize=7, loc='lower right')

        # ── Phase ─────────────────────────────────────────────────────────────
        ax = axes[row_phase, col_idx]
        ana_phase = np.degrees(np.unwrap(np.angle(ana_dense['H_acc_1dof'])))
        sim_phase = np.degrees(np.angle(HA_est))
        true_phase_bins = np.degrees(np.angle(H_true))

        ax.semilogx(f_dense, ana_phase, 'k--', lw=1.3, label='Analytical')
        ax.scatter(exc.freqs, sim_phase, color='crimson', s=20, zorder=5, label='Simulated')
        # Error indicators: residual per bin
        for k in range(len(exc.freqs)):
            err = ((sim_phase[k] - true_phase_bins[k] + 180) % 360) - 180
            if abs(err) > 2.0:
                ax.annotate(f'{err:+.1f}°', (exc.freqs[k], sim_phase[k]),
                            fontsize=6, color='red',
                            xytext=(0, 8), textcoords='offset points', ha='center')

        ax.axvline(f_base, color='purple', ls=':', lw=1.0)
        ax.axhline(-90, color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.set_ylabel('Phase (°)', fontsize=8)
        ax.set_ylim([-210, 30])
        ax.grid(True, which='both', alpha=0.3)
        if col_idx == 0:
            ax.text(-0.42, 0.5, row_labels[row_group * 2 + 1],
                    transform=ax.transAxes, rotation=90, va='center', fontsize=8)
        if row_phase == 3:
            ax.set_xlabel('Frequency (Hz)', fontsize=8)

fig.tight_layout(rect=[0.05, 0, 1, 1])
out_path = Path(__file__).parent.parent / 'fig_corner_accelerances.png'
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved {out_path}")
