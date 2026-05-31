"""Base parameter identification via amortized FRF neural network.

Pipeline:
  1. ExcitationSignal  — fixed multi-sine test signal (built once, reused)
  2. simulate_id       — simulate the ID test for a given SystemParams
  3. compute_frf       — extract accelerance FRF features from sensor data
  4. BaseIdentifierNet — MLP: FRF features → (m1, k1, ζ1)
  5. generate_dataset  — parallel simulation to build training data
  6. train_identifier  — standard Adam + cosine-LR training loop
  7. BaseIdentifier    — inference wrapper: runs the test, returns SystemParams
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.integrate import solve_ivp
from scipy.stats.qmc import Sobol, scale
from tqdm import tqdm

from src.dynamics import SystemParams, _ode_step

# Physical parameter ranges for base identification.
# Both the dataset sampler and the network's denormalization use these — single source of truth.
_PARAM_L = (10.0,   100.0, 0.05)   # [m1_min (kg), k1_min (N/m), zeta1_min]
_PARAM_U = (30.0,  1000.0, 0.15)   # [m1_max (kg), k1_max (N/m), zeta1_max]


@dataclass
class ExcitationSignal:
    """Fixed multi-sine excitation for base identification.

    All fields are derived from build() — do not construct directly.
    Frequencies are harmonic multiples of f0 = 1/T_analysis so the DFT
    has zero cross-bin leakage by construction.
    """
    freqs: np.ndarray       # (K,) Hz, harmonic multiples of f0 = 1/T_analysis
    amps: np.ndarray        # (K,) m, arm-constraint-limited
    phases: np.ndarray      # (K,) rad, Schroeder
    T_total: float          # total test duration (s)
    T_skip: float           # transient discard (s)
    fs: float               # sample rate (Hz)
    d_max: float            # 0.7 m
    dft_matrix: np.ndarray  # (K, N) complex, exact DFT at analysis window

    @classmethod
    def build(
        cls,
        K: int = 24,
        f_min: float = 0.15,
        f_max: float = 3.2,
        T_total: float = 34.0,
        T_skip: float = 1.0,
        fs: float = 25.0,
        d_max: float = 0.7,
        v_max: float = 1.5,
        a_max: float = 10.0,
        A_total_max: float = 0.05,
    ) -> ExcitationSignal:
        # Integer harmonic indices: guarantees exact DFT orthogonality over analysis window
        f_0   = 1.0 / (T_total - T_skip)
        k_min = int(np.ceil(f_min / f_0))
        k_max = int(np.floor(f_max / f_0))
        k_vals = np.unique(
            np.round(np.logspace(np.log10(k_min), np.log10(k_max), K)).astype(int)
        )
        K     = len(k_vals)
        freqs = k_vals * f_0

        # Schroeder phases: stagger sinusoid peaks to minimise crest factor
        k_idx  = np.arange(K, dtype=float)
        phases = -np.pi * k_idx * (k_idx - 1) / K

        # Amplitudes: tightest of displacement, velocity, acceleration constraints
        A_disp = 0.90 * d_max / 2 * np.ones(K)
        A_vel  = 0.70 * v_max  / (2 * np.pi * freqs)
        A_acc  = 0.70 * a_max  / (2 * np.pi * freqs) ** 2
        amps   = np.minimum(np.minimum(A_disp, A_vel), A_acc)

        # Rescale so sum(A_k) == A_total_max — keeps the arm near centre while
        # the base oscillates freely. FRF is a ratio so absolute level doesn't
        # matter; near-resonance amplification ensures good SNR.
        amps = amps * A_total_max / np.sum(amps)

        # Exact DFT matrix: (K, N) complex evaluated at analysis window time points
        N          = int((T_total - T_skip) * fs)
        t_analysis = T_skip + np.arange(N) / fs
        omega_k    = 2 * np.pi * freqs
        dft_matrix = np.exp(-1j * np.outer(omega_k, t_analysis))

        return cls(
            freqs=freqs, amps=amps, phases=phases,
            T_total=T_total, T_skip=T_skip, fs=fs, d_max=d_max,
            dft_matrix=dft_matrix,
        )

    def eval(self, t: float) -> tuple[float, float]:
        """Return (x2_ref, x2_ref_dot) at scalar time t."""
        arg        = 2 * np.pi * self.freqs * t + self.phases
        x2_ref     = self.d_max / 2 + float(np.sum(self.amps * np.sin(arg)))
        x2_ref_dot = float(np.sum(self.amps * 2 * np.pi * self.freqs * np.cos(arg)))
        return x2_ref, x2_ref_dot

    def eval_vec(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (x2_ref, x2_ref_dot) arrays for a time vector t.

        Uses outer product (K, N) to evaluate all harmonics at all time
        points in one NumPy call — replaces a Python loop over each step.
        """
        arg        = 2 * np.pi * self.freqs[:, None] * t[None, :] + self.phases[:, None]
        x2_ref     = self.d_max / 2 + np.sum(self.amps[:, None] * np.sin(arg), axis=0)
        x2_ref_dot = np.sum(
            self.amps[:, None] * 2 * np.pi * self.freqs[:, None] * np.cos(arg), axis=0
        )
        return x2_ref, x2_ref_dot


def _build_state_space(sys: SystemParams) -> tuple[np.ndarray, np.ndarray]:
    """Build (A, B) state-space matrices for the coupled 2-DOF system.

    State x = [x1, x1_dot, x2, x2_dot]; input u = [x2_ref, x2_ref_dot].
    ẋ = A x + B u (linearised around zero — the system IS linear).
    Shared by _warm_start_ic and compute_analytical_frf.
    """
    m1, m2, k1, k2 = sys.m1, sys.m2, sys.k1, sys.k2
    c1 = 2.0 * sys.zeta1 * np.sqrt(k1 * m1)
    c2 = 2.0 * sys.zeta2 * np.sqrt(k2 * m2)
    A = np.array([
        [0.0,      1.0,                  0.0,                   0.0],
        [-k1/m1,  -c1/m1,                k2/m1,                 c2/m1],
        [0.0,      0.0,                  0.0,                   1.0],
        [ k1/m1,   c1/m1, -(k2/m2 + k2/m1), -(c2/m2 + c2/m1)],
    ])
    B = np.array([
        [0.0,             0.0],
        [-k2/m1,         -c2/m1],
        [0.0,             0.0],
        [k2/m2 + k2/m1,   c2/m2 + c2/m1],
    ])
    return A, B


def _dynamics_id(
    t: float,
    state: np.ndarray,
    sys: SystemParams,
    exc: ExcitationSignal,
) -> np.ndarray:
    """ODE RHS for the identification test — uses ExcitationSignal as reference."""
    x2_ref, x2_ref_dot = exc.eval(t)
    return _ode_step(state, sys, x2_ref, x2_ref_dot)


def _warm_start_ic(sys: SystemParams, exc: ExcitationSignal) -> np.ndarray:
    """Compute steady-state initial conditions for the multi-sine excitation.

    Replaces x0 = [0, 0, d_max/2, 0] with the exact particular solution at t=0,
    eliminating the transient that would corrupt sub-resonant FRF bins.

    For each tone k with phasor X2_ref_k = -j·A_k·e^{jφ_k}:
        state_k = (jω_k·I − A)⁻¹ · b_eff_k · X2_ref_k
    x0 = DC_offset + Σ_k Re[state_k]

    Uses a batched solve across all K harmonics (one LAPACK call instead of K).
    """
    A, B = _build_state_space(sys)
    I4   = np.eye(4)

    omega_k = 2.0 * np.pi * exc.freqs          # (K,)
    s_k     = 1j * omega_k                      # (K,) purely imaginary

    # Stack (jω_k·I - A) for all harmonics: shape (K, 4, 4)
    sI_A  = s_k[:, None, None] * I4[None] - A[None]
    # Effective input column b_eff = B[:,0] + jω·B[:,1]: shape (K, 4)
    b_eff = B[:, 0][None] + s_k[:, None] * B[:, 1][None]
    # Trailing dim makes each b_eff[k] an explicit (4,1) column vector —
    # required for numpy ≥ 2.0 which no longer infers this from shape alone.
    R_all = np.linalg.solve(sI_A, b_eff[:, :, None])[:, :, 0]  # (K, 4)

    phasors = -1j * exc.amps * np.exp(1j * exc.phases)   # (K,) phasor for sin(ωt+φ)
    x0 = np.array([0.0, 0.0, exc.d_max / 2, 0.0])
    x0 += np.sum(np.real(R_all * phasors[:, None]), axis=0)
    return x0


def simulate_id(sys: SystemParams, exc: ExcitationSignal) -> dict[str, np.ndarray]:
    """Simulate the identification test. Returns analysis-window arrays.

    Time grid aligns exactly with exc.dft_matrix time points so DFT is exact.
    Analysis window = [T_skip, T_total]; full arrays also returned for plotting.
    """
    N_skip  = int(exc.T_skip * exc.fs)
    N_anal  = exc.dft_matrix.shape[1]
    N_total = N_skip + N_anal
    t_eval  = np.arange(N_total) / exc.fs

    x0  = _warm_start_ic(sys, exc)
    sol = solve_ivp(
        _dynamics_id,
        (0.0, t_eval[-1]),
        x0,
        t_eval=t_eval,
        args=(sys, exc),
        method='DOP853',
        rtol=1e-8,
        atol=1e-10,
    )

    # Reconstruct force_arm and x1_ddot from the solved state — vectorised over
    # the full time grid to avoid a per-step Python loop.
    c1 = 2.0 * sys.zeta1 * np.sqrt(sys.k1 * sys.m1)
    c2 = 2.0 * sys.zeta2 * np.sqrt(sys.k2 * sys.m2)
    x2_ref_arr, x2_ref_dot_arr = exc.eval_vec(t_eval)
    force_arm = sys.k2 * (x2_ref_arr - sol.y[2]) + c2 * (x2_ref_dot_arr - sol.y[3])
    x1_ddot   = (-c1 * sol.y[1] - sys.k1 * sol.y[0] - force_arm) / sys.m1

    sl = slice(N_skip, N_total)
    return {
        't':              t_eval[sl],
        'x1_ddot':        x1_ddot[sl],
        'force_arm':      force_arm[sl],
        'x1':             sol.y[0, sl],
        'x1_dot':         sol.y[1, sl],
        'x2':             sol.y[2, sl],
        'x2_dot':         sol.y[3, sl],
        'x2_ref':         x2_ref_arr[sl],
        # Full arrays for Figure 1 (time-domain excitation plot)
        't_full':         t_eval,
        'x1_full':        sol.y[0],
        'x1_ddot_full':   x1_ddot,
        'force_arm_full': force_arm,
        'x2_ref_full':    x2_ref_arr,
    }


def compute_analytical_frf(
    sys: SystemParams,
    freqs_hz: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute analytical FRFs for the full 2-DOF coupled system.

    Uses a batched (sI-A) solve across all frequencies (one LAPACK call).
    Returns complex arrays per frequency:
      H_acc_1dof : X1_ddot / F_arm  — 1-DOF base accelerance (used by ID NN)
      H_x1       : X1     / X2_ref  — base displacement TF
      H_x2       : X2     / X2_ref  — arm extension TF
      H_p        : P      / X2_ref  — world EE position TF (P = X1+X2)
      H_drf      : F_arm  / X2_ref  — drive response function
    """
    A, B = _build_state_space(sys)
    m1, k1 = sys.m1, sys.k1
    c1 = 2.0 * sys.zeta1 * np.sqrt(k1 * m1)
    c2 = 2.0 * sys.zeta2 * np.sqrt(sys.k2 * sys.m2)

    C_x1 = np.array([1.0, 0.0, 0.0, 0.0])
    C_x2 = np.array([0.0, 0.0, 1.0, 0.0])
    C_p  = np.array([1.0, 0.0, 1.0, 0.0])

    omega = 2.0 * np.pi * freqs_hz   # (n,)
    s     = 1j * omega               # (n,)

    # Batched solve: (sI - A) shape (n, 4, 4), b_eff shape (n, 4)
    I4    = np.eye(4)
    sI_A  = s[:, None, None] * I4[None] - A[None]
    b_eff = B[:, 0][None] + s[:, None] * B[:, 1][None]
    R_all = np.linalg.solve(sI_A, b_eff[:, :, None])[:, :, 0]   # (n, 4)

    H_x1 = R_all @ C_x1
    H_x2 = R_all @ C_x2
    H_p  = R_all @ C_p

    # 1-DOF accelerance: simple SDOF formula since base is decoupled in ID mode
    H_acc_1dof = omega ** 2 / (-m1 * omega ** 2 + 1j * c1 * omega + k1)
    Z2  = sys.k2 + 1j * omega * c2
    H_drf = Z2 * (1.0 - H_x2)

    return {
        'H_acc_1dof': H_acc_1dof,
        'H_x1':       H_x1,
        'H_x2':       H_x2,
        'H_p':        H_p,
        'H_drf':      H_drf,
    }


def compute_frf(
    x1_ddot: np.ndarray,
    force_arm: np.ndarray,
    exc: ExcitationSignal,
) -> np.ndarray:
    """Compute FRF features from analysis-window sensor data.

    Exact DFT via pre-built matrix multiply — zero spectral leakage because
    frequencies are integer multiples of f0.  SNR ∝ √N (coherent averaging).

    Returns (2K,) float32: [log|HA(ω1)|…log|HA(ωK)|, ∠HA(ω1)…∠HA(ωK)]
    Phase is unwrapped to remove 2π jumps that would confuse the network.
    """
    X_acc   = exc.dft_matrix @ x1_ddot    # (K,) complex DFT at excitation freqs
    X_force = exc.dft_matrix @ force_arm  # (K,)
    HA = X_acc / X_force                  # complex accelerance H = X_ddot / F
    log_mags = np.log(np.abs(HA) + 1e-12)
    phases   = np.unwrap(np.angle(HA))    # continuous phase — removes wrap discontinuities
    return np.concatenate([log_mags, phases]).astype(np.float32)


class BaseIdentifierNet(nn.Module):
    """3-layer MLP mapping FRF features to (m1, k1, ζ1).

    Outputs are normalized to [0, 1] during training (MSE in normalized space
    — no per-output weighting needed since all outputs span exactly [0, 1]).
    At inference, predict() denormalizes back to physical units.

    Physical ranges match _PARAM_L / _PARAM_U above.
    """

    M1_MIN, M1_MAX = _PARAM_L[0], _PARAM_U[0]   # kg
    K1_MIN, K1_MAX = _PARAM_L[1], _PARAM_U[1]   # N/m
    Z1_MIN, Z1_MAX = _PARAM_L[2], _PARAM_U[2]

    def __init__(self, n_features: int = 48, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden),     nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden),     nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, 3),
        )
        # Stored as plain tensors (not parameters), used for vectorized norm/denorm
        mins   = torch.tensor([self.M1_MIN, self.K1_MIN, self.Z1_MIN])
        ranges = torch.tensor([self.M1_MAX - self.M1_MIN,
                                self.K1_MAX - self.K1_MIN,
                                self.Z1_MAX - self.Z1_MIN])
        self._mins   = mins
        self._ranges = ranges

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 3) raw logits (trained to lie near [0, 1])."""
        return self.net(x)

    def _normalize_targets(self, y: torch.Tensor) -> torch.Tensor:
        """Map physical [m1, k1, ζ1] → [0, 1] per output (vectorized)."""
        return (y - self._mins) / self._ranges

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return physical (m1, k1, ζ1) denormalized from [0, 1] space."""
        norm = self.forward(x).clamp(0.0, 1.0)
        phys = norm * self._ranges + self._mins
        return phys[:, 0], phys[:, 1], phys[:, 2]

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """MSE in normalized [0, 1] space."""
        pred   = self.forward(x)
        target = self._normalize_targets(y)
        return F.mse_loss(pred, target)


def _simulate_one(args: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Single-sample worker for parallel dataset generation (module-level for pickling)."""
    m1, k1, zeta1, k2_id, sigma_acc, sigma_enc, exc, seed = args
    rng = np.random.default_rng(seed)
    sys = SystemParams(m1=m1, k1=k1, zeta1=zeta1, k2=k2_id, m2=10.0, zeta2=0.707)
    data = simulate_id(sys, exc)
    x1_ddot_noisy   = data['x1_ddot']   + rng.normal(0.0, sigma_acc, len(data['x1_ddot']))
    # Dominant encoder noise path: position noise amplified by k2 → force noise
    force_arm_noisy = data['force_arm'] + rng.normal(0.0, k2_id * sigma_enc, len(data['force_arm']))
    features = compute_frf(x1_ddot_noisy, force_arm_noisy, exc)
    y = np.array([m1, k1, zeta1], dtype=np.float32)
    return features, y


def generate_dataset(
    n_samples: int = 50_000,
    exc: ExcitationSignal | None = None,
    k2_id: float = 5000.0,
    sigma_acc: float = 0.05,
    sigma_enc: float = 0.0001,
    seed: int = 42,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate training data via parallel simulation across parameter space.

    Samples (m1, k1, ζ1) using a Sobol low-discrepancy sequence over _PARAM_L/_PARAM_U
    for better space coverage than random sampling at small n.

    Returns X: (n, 2K) FRF features,  y: (n, 3) [m1, k1, zeta1]
    """
    if exc is None:
        exc = ExcitationSignal.build()
    rng     = np.random.default_rng(seed)
    sampler = Sobol(d=3, scramble=True, seed=seed)
    params  = scale(sampler.random(n=n_samples),
                    l_bounds=list(_PARAM_L),
                    u_bounds=list(_PARAM_U))
    m1_arr, k1_arr, z1_arr = params[:, 0], params[:, 1], params[:, 2]
    seeds = rng.integers(0, 2 ** 31, n_samples)

    args_list = [
        (m1_arr[i], k1_arr[i], z1_arr[i], k2_id, sigma_acc, sigma_enc, exc, seeds[i])
        for i in range(n_samples)
    ]

    results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_simulate_one)(a)
        for a in tqdm(args_list, desc="Generating dataset", unit="sim")
    )

    X = np.stack([r[0] for r in results])
    y = np.stack([r[1] for r in results])
    return X.astype(np.float32), y.astype(np.float32)


def train_identifier(
    net: BaseIdentifierNet,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 200,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_frac: float = 0.1,
    save_path: str | Path | None = None,
) -> dict[str, list[float]]:
    """Train BaseIdentifierNet. Returns loss history dict with train/val keys.

    Uses Adam with cosine LR decay (lr → lr/100 over `epochs`).
    Best-val-loss weights are saved to save_path if provided.
    """
    N       = len(X)
    n_val   = max(1, int(N * val_frac))
    n_train = N - n_val

    idx     = np.random.default_rng(0).permutation(N)
    X_train = torch.from_numpy(X[idx[:n_train]])
    y_train = torch.from_numpy(y[idx[:n_train]])
    X_val   = torch.from_numpy(X[idx[n_train:]])
    y_val   = torch.from_numpy(y[idx[n_train:]])

    loader    = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train, y_train),
        batch_size=batch_size, shuffle=True,
    )
    opt       = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr / 100)

    history: dict[str, list[float]] = {'train_loss': [], 'val_loss': []}
    best_val = float('inf')

    net.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_b, y_b in loader:
            opt.zero_grad()
            loss = net.compute_loss(X_b, y_b)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(X_b)
        scheduler.step()

        net.eval()
        with torch.no_grad():
            val_loss = net.compute_loss(X_val, y_val).item()
        net.train()

        history['train_loss'].append(epoch_loss / n_train)
        history['val_loss'].append(val_loss)

        if val_loss < best_val and save_path is not None:
            best_val = val_loss
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), save_path)

    net.eval()
    return history


class BaseIdentifier:
    """Inference wrapper: runs the multi-sine test and returns estimated SystemParams."""

    DEFAULT_WEIGHTS = Path(__file__).parent.parent / "weights" / "identifier.pt"

    def __init__(self, net: BaseIdentifierNet, exc: ExcitationSignal, k2_id: float = 5000.0) -> None:
        self.net   = net
        self.exc   = exc
        self.k2_id = k2_id

    @classmethod
    def load(cls, weights_path: str | Path | None = None, k2_id: float = 5000.0) -> BaseIdentifier:
        if weights_path is None:
            weights_path = cls.DEFAULT_WEIGHTS
        state      = torch.load(weights_path, map_location='cpu', weights_only=True)
        # Infer architecture from saved weights to avoid n_features mismatch
        n_features = state['net.0.weight'].shape[1]
        hidden     = state['net.0.weight'].shape[0]
        exc        = ExcitationSignal.build()
        net        = BaseIdentifierNet(n_features=n_features, hidden=hidden)
        net.load_state_dict(state)
        net.eval()
        return cls(net=net, exc=exc, k2_id=k2_id)

    def run_test(self, sys: SystemParams) -> SystemParams:
        """Run the multi-sine identification test and return estimated parameters.

        In simulation: sys provides the true dynamics to identify.
        On hardware: sensor data would be passed in directly.
        """
        sys_for_test = SystemParams(
            m1=sys.m1, k1=sys.k1, zeta1=sys.zeta1,
            k2=self.k2_id, m2=10.0, zeta2=0.707,
        )
        data     = simulate_id(sys_for_test, self.exc)
        features = compute_frf(data['x1_ddot'], data['force_arm'], self.exc)
        x        = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            m1, k1, zeta1 = self.net.predict(x)
        return SystemParams(
            m1=float(m1[0]), k1=float(k1[0]), zeta1=float(zeta1[0]),
            k2=self.k2_id, m2=10.0, zeta2=0.707,
        )
