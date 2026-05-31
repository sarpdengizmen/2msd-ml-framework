"""Visualise the Sobol parameter-space sampling used for dataset generation.

Run:
    python scripts/12_plot_sampling_space.py

Produces:
    fig_sampling_space.png — 3-D scatter of (m1, k1, zeta1) Sobol points
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.stats.qmc import Sobol, scale

# ── Config ────────────────────────────────────────────────────────────────────
N_PLOT = 64
SEED   = 42
BOUNDS = dict(
    m1    = (10.0,   30.0),
    k1    = (100.0, 1000.0),
    zeta1 = (0.05,   0.15),
)
# ─────────────────────────────────────────────────────────────────────────────

sampler = Sobol(d=3, scramble=True, seed=SEED)
unit    = sampler.random(n=N_PLOT)
params  = scale(unit,
                l_bounds=[v[0] for v in BOUNDS.values()],
                u_bounds=[v[1] for v in BOUNDS.values()])

m1_pts    = params[:, 0]
k1_pts    = params[:, 1]
zeta1_pts = params[:, 2]

fig = plt.figure(figsize=(8, 6))
ax  = fig.add_subplot(111, projection='3d')

sc = ax.scatter(m1_pts, k1_pts, zeta1_pts,
                c=zeta1_pts, cmap='viridis',
                s=60, alpha=0.85, edgecolors='k', linewidths=0.4)

cbar = fig.colorbar(sc, ax=ax, pad=0.12, shrink=0.6)
cbar.set_label(r'$\zeta_1$  (–)', fontsize=10)

ax.set_xlabel(r'$m_1$  (kg)',   fontsize=11, labelpad=8)
ax.set_ylabel(r'$k_1$  (N/m)', fontsize=11, labelpad=8)
ax.set_zlabel(r'$\zeta_1$  (–)', fontsize=11, labelpad=8)
ax.set_title(f'Sobol parameter-space sampling\n({N_PLOT} points, 3 parameters)',
             fontsize=12, pad=12)

ax.set_xlim(BOUNDS['m1'])
ax.set_ylim(BOUNDS['k1'])
ax.set_zlim(BOUNDS['zeta1'])

ax.view_init(elev=22, azim=35)

fig.tight_layout()
out = Path('fig_sampling_space.png')
fig.savefig(out, dpi=150)
print(f"Saved {out}")
