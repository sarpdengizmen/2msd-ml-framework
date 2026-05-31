"""End-to-end base parameter identification demo.

Run:
    python scripts/10_identify_base_params.py [--n-train N]

    --n-train   samples to train on (default: MAX_TRAIN=5000)
                must be <= MAX_TRAIN; uses the first N rows of the
                master Sobol dataset so subsets are always nested.

Produces:
    Figure 1 — excitation signal (time domain)
    Figure 2 — FRF Bode plot (estimated vs analytical)
    Figure 3 — training loss curves
    Figure 4 — parity plots (predicted vs true) on test set
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless — remove if running interactively
import matplotlib.pyplot as plt
import torch

from src.dynamics import SystemParams
from src.identifier import (
    ExcitationSignal, simulate_id, compute_frf, compute_analytical_frf,
    generate_dataset, BaseIdentifierNet, train_identifier, BaseIdentifier,
)
from src.dynamics import coupled_modes

# ── CLI ──────────────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser()
_parser.add_argument('--n-train', type=int, default=None,
                     help='Training samples to use (default: MAX_TRAIN)')
_args = _parser.parse_args()

# ── Config ──────────────────────────────────────────────────────────────────
MAX_TRAIN  = 65536           # used only when generating the master dataset for the first time (power of 2 for Sobol)
N_EPOCHS   = 100
BATCH_SIZE = 256
K2_ID      = 5000.0
ROOT       = Path(__file__).parent.parent
DATASET    = ROOT / "data" / "id_dataset.npz"   # fixed name — delete to regenerate
SEED       = 42
TRUE_SYS   = SystemParams(m1=20.0, k1=100.0, zeta1=0.05, k2=K2_ID, m2=10.0, zeta2=0.707)

N_TRAIN = _args.n_train if _args.n_train is not None else MAX_TRAIN

WEIGHTS = ROOT / "weights" / f"identifier_n{N_TRAIN}.pt"
print(f"N_TRAIN={N_TRAIN}  N_EPOCHS={N_EPOCHS}")
# ─────────────────────────────────────────────────────────────────────────────

exc = ExcitationSignal.build()


# ── Figure 1: Excitation signal — time domain + input spectrum ───────────────
print("Simulating identification test...")
data = simulate_id(TRUE_SYS, exc)

t_full      = data['t_full']
x2_ref_full = data['x2_ref_full']
force_full  = data['force_arm_full']

# Coupled natural frequencies for the identification stiffness k2=K2_ID
omega_low, omega_high = coupled_modes(TRUE_SYS.m1, TRUE_SYS.m2, TRUE_SYS.k1, K2_ID)
f_low  = omega_low  / (2 * np.pi)
f_high = omega_high / (2 * np.pi)

fig1, axes = plt.subplots(3, 1, figsize=(10, 9))

axes[0].plot(t_full, x2_ref_full, color='steelblue', lw=0.8)
axes[0].axvline(exc.T_skip, color='r', ls='--', label=f'Analysis start t={exc.T_skip}s')
axes[0].set_ylabel('x2_ref (m)')
axes[0].set_title('Excitation Signal — Multi-Sine Reference Trajectory')
axes[0].legend()
axes[0].set_ylim([0.0, 0.7])

axes[1].plot(t_full, force_full, color='darkorange', lw=0.8)
axes[1].axvline(exc.T_skip, color='r', ls='--')
axes[1].set_ylabel('force_arm (N)')
axes[1].set_title('Arm Force (input to base dynamics)')

# Input spectrum: amplitude per component vs frequency
axes[2].stem(exc.freqs, exc.amps * 1e3, linefmt='steelblue', markerfmt='o',
             basefmt='k-', label='x2_ref amplitude (mm)')
axes[2].axvline(f_low,  color='g',  ls='--', lw=1.5, label=f'ω_low  = {f_low:.2f} Hz')
axes[2].axvline(f_high, color='r',  ls='--', lw=1.5, label=f'ω_high = {f_high:.2f} Hz')
axes[2].set_xlabel('Frequency (Hz)')
axes[2].set_ylabel('Amplitude (mm)')
axes[2].set_title('Input Spectrum — Multi-Sine Components and Coupled Natural Frequencies')
axes[2].legend()
axes[2].set_xscale('log')

fig1.tight_layout()
fig1.savefig('fig1_excitation.png', dpi=150)
print("Saved fig1_excitation.png")


# ── Figure 2: Transmissibility + tracking FRFs ───────────────────────────────
features = compute_frf(data['x1_ddot'], data['force_arm'], exc)  # kept for network input

# Dense frequency grid for smooth analytical curves (0.05 – 10 Hz)
f_dense   = np.logspace(np.log10(0.05), np.log10(10.0), 500)
ana_dense = compute_analytical_frf(TRUE_SYS, f_dense)

# ── Transmissibility X1_ddot/X2_ref_ddot and tracking X2_actual/X2_ref ───────
# X1_ddot/X2_ref_ddot = H_x1 analytically (the -ω² factors cancel).
# Peaks at the coupled natural frequencies f_low, f_high.
omega_k    = 2.0 * np.pi * exc.freqs
x2_ref_ac  = data['x2_ref'] - exc.d_max / 2       # remove nominal d_max/2 offset
x2_act_ac  = data['x2']     - exc.d_max / 2       # same offset — avoids DC bleed at off-grid freqs
X_x1ddot   = exc.dft_matrix @ data['x1_ddot']      # DFT of base acceleration
X_x2ref    = exc.dft_matrix @ x2_ref_ac            # DFT of reference (AC)
X_x2actual = exc.dft_matrix @ x2_act_ac            # DFT of actual relative arm displacement

H_trans = X_x1ddot / (-omega_k**2 * X_x2ref)      # X1_ddot / X2_ref_ddot  ≡ H_x1
H_track = X_x2actual / X_x2ref                     # X2_actual / X2_ref     ≡ H_x2

# Accelerance: X1_ddot / F_arm — the actual network input features
X_force  = exc.dft_matrix @ data['force_arm']
HA_est   = X_x1ddot / X_force                      # estimated accelerance at excitation freqs
f_base   = np.sqrt(TRUE_SYS.k1 / TRUE_SYS.m1) / (2 * np.pi)  # 1-DOF resonance

fig2, axes = plt.subplots(2, 3, figsize=(20, 8))

# ─ Panel A: Transmissibility magnitude — peaks at coupled modes ─
ax = axes[0, 0]
ax.semilogx(f_dense, 20 * np.log10(np.abs(ana_dense['H_x1']) + 1e-12),
            'k--', lw=1.5, label='Analytical H_x1 (2-DOF)')
ax.scatter(exc.freqs, 20 * np.log10(np.abs(H_trans) + 1e-12),
           color='steelblue', zorder=5, label='Estimated X1_ddot/X2_ref_ddot')
ax.axvline(f_low,  color='g', ls=':', lw=1.2, label=f'ω_low  {f_low:.2f} Hz')
ax.axvline(f_high, color='r', ls=':', lw=1.2, label=f'ω_high {f_high:.2f} Hz (outside band)')
ax.set_ylabel('|X1_ddot / X2_ref_ddot| (dB)')
ax.set_title(f'Transmissibility — m1={TRUE_SYS.m1}, k1={TRUE_SYS.k1}, ζ1={TRUE_SYS.zeta1}')
ax.legend(fontsize=8)

# ─ Panel B: Transmissibility phase ─
ax = axes[1, 0]
ax.semilogx(f_dense, np.degrees(np.unwrap(np.angle(ana_dense['H_x1']))),
            'k--', lw=1.5, label='Analytical H_x1')
ax.scatter(exc.freqs, np.degrees(np.unwrap(np.angle(H_trans))),
           color='darkorange', zorder=5, label='Estimated')
ax.axvline(f_low,  color='g', ls=':', lw=1.2)
ax.axvline(f_high, color='r', ls=':', lw=1.2)
ax.set_ylabel('Phase (deg)')
ax.set_xlabel('Frequency (Hz)')
ax.set_title('Transmissibility Phase')
ax.legend(fontsize=8)

# ─ Panel C: Response DTFs magnitude (X1, X2, P from X2_ref) ─
ax = axes[0, 1]
ax.semilogx(f_dense, 20 * np.log10(np.abs(ana_dense['H_x1']) + 1e-12),
            color='steelblue', lw=1.5, label='H_x1 = X1/X2_ref (base)')
ax.semilogx(f_dense, 20 * np.log10(np.abs(ana_dense['H_x2']) + 1e-12),
            color='darkorange', lw=1.5, label='H_x2 = X2/X2_ref (arm)')
ax.semilogx(f_dense, 20 * np.log10(np.abs(ana_dense['H_p'])  + 1e-12),
            color='green', lw=1.5, label='H_p  = P/X2_ref  (world EE)')
ax.axvline(f_low,  color='k', ls='--', lw=1.0, label=f'ω_low  {f_low:.2f} Hz')
ax.axvline(f_high, color='k', ls=':',  lw=1.0, label=f'ω_high {f_high:.2f} Hz')
ax.set_ylabel('Magnitude (dB re 1 m/m)')
ax.set_title('Response DTFs (Displacement Transfer Functions from X2_ref)')
ax.legend(fontsize=8)
ax.set_ylim([-60, 40])

# ─ Panel D: Arm tracking quality X2_actual / X2_ref ─
ax = axes[1, 1]
ax.semilogx(f_dense, 20 * np.log10(np.abs(ana_dense['H_x2']) + 1e-12),
            'k--', lw=1.5, label='Analytical H_x2 (ideal tracking)')
ax.scatter(exc.freqs, 20 * np.log10(np.abs(H_track) + 1e-12),
           color='green', zorder=5, s=30, label='Simulated X2_actual/X2_ref')
ax.axhline(0, color='gray', ls=':', lw=1.0, label='0 dB = perfect tracking')
ax.axvline(f_low,  color='g', ls=':', lw=1.2, label=f'ω_low  {f_low:.2f} Hz')
ax.axvline(f_high, color='r', ls=':', lw=1.2, label=f'ω_high {f_high:.2f} Hz')
ax.set_ylabel('|X2_actual / X2_ref| (dB)')
ax.set_xlabel('Frequency (Hz)')
ax.set_title('Arm Tracking Quality — X2_actual / X2_ref')
ax.legend(fontsize=8)

# ─ Panel E: Accelerance magnitude — what the network actually receives ─
ax = axes[0, 2]
ax.semilogx(f_dense, 20 * np.log10(np.abs(ana_dense['H_acc_1dof']) + 1e-12),
            'k--', lw=1.5, label='Analytical H_acc (1-DOF)')
ax.scatter(exc.freqs, 20 * np.log10(np.abs(HA_est) + 1e-12),
           color='crimson', zorder=5, s=30, label='Estimated X1_ddot / F_arm')
ax.axvline(f_base, color='purple', ls='--', lw=1.5,
           label=f'√(k1/m1)/2π = {f_base:.2f} Hz')
ax.set_ylabel('|X1_ddot / F_arm| (dB re m/s²/N)')
ax.set_title(f'Accelerance — network input feature\nm1={TRUE_SYS.m1}, k1={TRUE_SYS.k1}, ζ1={TRUE_SYS.zeta1}')
ax.legend(fontsize=8)

# ─ Panel F: Accelerance phase ─
ax = axes[1, 2]
ax.semilogx(f_dense, np.degrees(np.unwrap(np.angle(ana_dense['H_acc_1dof']))),
            'k--', lw=1.5, label='Analytical H_acc (1-DOF)')
ax.scatter(exc.freqs, np.degrees(np.unwrap(np.angle(HA_est))),
           color='crimson', zorder=5, s=30, label='Estimated')
ax.axvline(f_base, color='purple', ls='--', lw=1.5, label=f'{f_base:.2f} Hz')
ax.set_ylabel('Phase (deg)')
ax.set_xlabel('Frequency (Hz)')
ax.set_title('Accelerance Phase')
ax.legend(fontsize=8)

fig2.tight_layout()
fig2.savefig('fig2_frf.png', dpi=150)
print("Saved fig2_frf.png")


# ── Load or generate master dataset ──────────────────────────────────────────
n_features = 2 * len(exc.freqs)
if DATASET.exists():
    print(f"Loading cached master dataset from {DATASET}")
    d = np.load(DATASET)
    X_tv, y_tv, X_test, y_test = d['X_tv'], d['y_tv'], d['X_test'], d['y_test']
else:
    print(f"Generating master dataset ({MAX_TRAIN} Sobol samples, will cache to {DATASET})...")
    X, y = generate_dataset(n_samples=MAX_TRAIN, exc=exc, k2_id=K2_ID, seed=SEED)

    # Sequential split — preserves Sobol order so X_tv[:N] is always well-spread
    n_test = int(MAX_TRAIN * 0.10)
    X_tv,  y_tv  = X[:-n_test], y[:-n_test]   # first 90% in Sobol order
    X_test, y_test = X[-n_test:], y[-n_test:]  # last 10% as held-out test

    DATASET.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DATASET, X_tv=X_tv, y_tv=y_tv, X_test=X_test, y_test=y_test)
    print(f"Master dataset cached to {DATASET}")

# Subset to requested training size (first N rows = best-spread Sobol prefix)
if N_TRAIN > len(X_tv):
    raise ValueError(
        f"--n-train {N_TRAIN} exceeds available training rows ({len(X_tv)}). "
        f"Delete {DATASET} and re-run to generate a larger master dataset."
    )
X_train = X_tv[:N_TRAIN]
y_train = y_tv[:N_TRAIN]
print(f"Using {len(X_train)} of {len(X_tv)} available training samples")

# ── Train or load weights ─────────────────────────────────────────────────────
if WEIGHTS.exists():
    print(f"Loading existing weights from {WEIGHTS}")
    net = BaseIdentifierNet(n_features=n_features)
    net.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    net.eval()
    history = None
else:
    print(f"Training for {N_EPOCHS} epochs...")
    net = BaseIdentifierNet(n_features=n_features)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    history = train_identifier(net, X_train, y_train, epochs=N_EPOCHS,
                               batch_size=BATCH_SIZE, save_path=WEIGHTS)
    print(f"Best weights saved to {WEIGHTS}")


# ── Figure 3: Training curves ─────────────────────────────────────────────────
if history is not None:
    fig3, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(history['train_loss'], label='Train loss')
    ax.semilogy(history['val_loss'],   label='Val loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title(f'Training Curves  (n_train={N_TRAIN})')
    ax.legend()
    fig3.tight_layout()
    fig3.savefig('fig3_training.png', dpi=150)
    print("Saved fig3_training.png")
else:
    print("Skipping Fig 3 (weights loaded from cache)")


# ── Figure 4: Parity plots ────────────────────────────────────────────────────
net.eval()
with torch.no_grad():
    m1_pred, k1_pred, z1_pred = net.predict(torch.from_numpy(X_test))
m1_pred = m1_pred.numpy()
k1_pred = k1_pred.numpy()
z1_pred = z1_pred.numpy()

m1_true = y_test[:, 0]
k1_true = y_test[:, 1]
z1_true = y_test[:, 2]

fig4, axes = plt.subplots(1, 3, figsize=(14, 4))


def parity_panel(ax, true, pred, label, log_scale):
    err = np.abs(pred - true) / true if log_scale else np.abs(pred - true)
    sc = ax.scatter(true, pred, c=err, cmap='viridis', s=8, alpha=0.6)
    plt.colorbar(sc, ax=ax, label='Rel. error' if log_scale else 'Abs. error')
    lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='Perfect')
    if log_scale:
        ax.set_xscale('log')
        ax.set_yscale('log')
    ax.set_xlabel(f'{label} true')
    ax.set_ylabel(f'{label} predicted')
    ax.set_title(label)
    ax.legend(fontsize=8)


parity_panel(axes[0], m1_true, m1_pred, 'm1 (kg)',  log_scale=True)
parity_panel(axes[1], k1_true, k1_pred, 'k1 (N/m)', log_scale=True)
parity_panel(axes[2], z1_true, z1_pred, 'zeta1 (-)', log_scale=False)

fig4.suptitle(f'Parity Plots — Test Set Predictions  (n_train={N_TRAIN})', fontsize=12)
fig4.tight_layout()
fig4.savefig('fig4_parity.png', dpi=150)
print("Saved fig4_parity.png")


# ── Inference demo ────────────────────────────────────────────────────────────
identifier = BaseIdentifier(net=net, exc=exc, k2_id=K2_ID)
estimated  = identifier.run_test(TRUE_SYS)
print("\n── Identification Result ──")
print(f"  True:      m1={TRUE_SYS.m1:.1f} kg,  k1={TRUE_SYS.k1:.0f} N/m,  ζ1={TRUE_SYS.zeta1:.3f}")
print(f"  Estimated: m1={estimated.m1:.2f} kg, k1={estimated.k1:.1f} N/m, ζ1={estimated.zeta1:.4f}")
