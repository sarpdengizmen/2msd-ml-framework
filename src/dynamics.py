import numpy as np
from dataclasses import dataclass
from scipy.linalg import eigh


@dataclass
class SystemParams:
    """Physical parameters of the 2-DOF base+arm system.

    m1/k1/zeta1 describe the base (cart on spring-damper).
    m2/k2/zeta2 describe the arm's impedance controller.
    k2 is also the free BO parameter tuned by the optimizer.
    """
    m1: float
    k1: float
    zeta1: float
    k2: float = 0.0
    m2: float = 10.0
    zeta2: float = 0.707


def coupled_modes(m1: float, m2: float, k1: float, k2: float) -> tuple[float, float]:
    """Return (ω_low, ω_high) undamped natural frequencies of the coupled 2-DOF system.

    Solves K v = ω² M v. ω_low is the in-phase mode — the resonance to drive
    for maximum outreach. sqrt(k1/m1) lies *between* ω_low and ω_high (anti-resonance).
    """
    M = np.diag([m1, m2])
    K = np.array([[k1 + k2, -k2], [-k2, k2]], dtype=float)
    eigs = np.sort(eigh(K, M, eigvals_only=True))
    return float(np.sqrt(eigs[0])), float(np.sqrt(eigs[1]))


@dataclass
class SignalParams:
    """Trajectory parameters for the impedance-control reference signal.

    A     : oscillation amplitude (m)
    omega : drive frequency (rad/s) — set to ω_low for resonance pumping
    phi   : phase offset (rad)
    t_h   : hold time — oscillation stops, EE coasts to apex (s)
    t_r   : ramp-up duration for the cosine envelope (s)
    T     : total simulation duration = t_h + T_excess (s)
    """
    A: float
    omega: float
    phi: float
    t_h: float
    t_r: float
    T: float


def _ode_step(
    state: np.ndarray,
    sys: SystemParams,
    x2_ref: float,
    x2_ref_dot: float,
) -> np.ndarray:
    """Core equations of motion shared by dynamics() and _dynamics_id().

    Impedance control: the arm tracks x2_ref via a virtual spring-damper
    (force_arm = k2*(x2_ref - x2) + c2*(x2_ref_dot - x2_dot)).
    The base reacts to -force_arm (Newton's 3rd law).
    Returns [x1_dot, x1_ddot, x2_dot, x2_ddot].
    """
    x1, x1_dot, x2, x2_dot = state
    c1 = 2.0 * sys.zeta1 * np.sqrt(sys.k1 * sys.m1)
    c2 = 2.0 * sys.zeta2 * np.sqrt(sys.k2 * sys.m2)
    force_arm = sys.k2 * (x2_ref - x2) + c2 * (x2_ref_dot - x2_dot)
    x1_ddot = (-c1 * x1_dot - sys.k1 * x1 - force_arm) / sys.m1
    x2_ddot = force_arm / sys.m2 - x1_ddot   # coupled via the shared force
    return np.array([x1_dot, x1_ddot, x2_dot, x2_ddot])


def reference_signal(t: float, sp: SignalParams, d_max: float = 0.7) -> tuple[float, float, float]:
    """Return (x2_ref, x2_ref_dot, x2_ref_ddot) at scalar time t.

    Shape: A·w(t)·sin(ω·t+φ) + d_max/2, where w(t) is a cosine ramp
    [0→1] over [0, t_r]. After t_h the reference freezes so the arm
    coasts freely to its apex (derivatives become 0).
    """
    t_eval = min(t, sp.t_h)

    if t_eval < sp.t_r:
        alpha  = np.pi / sp.t_r
        w      = 0.5 * (1.0 - np.cos(alpha * t_eval))
        w_dot  = 0.5 * alpha * np.sin(alpha * t_eval)
        w_ddot = 0.5 * alpha ** 2 * np.cos(alpha * t_eval)
    else:
        w, w_dot, w_ddot = 1.0, 0.0, 0.0

    arg      = sp.omega * t_eval + sp.phi
    sin_term = np.sin(arg)
    cos_term = np.cos(arg)
    x2_ref   = d_max / 2 + sp.A * w * sin_term

    if t >= sp.t_h:
        x2_ref_dot = x2_ref_ddot = 0.0
    else:
        x2_ref_dot  = sp.A * (w_dot * sin_term + w * sp.omega * cos_term)
        x2_ref_ddot = sp.A * (
            w_ddot * sin_term
            + 2.0 * w_dot * sp.omega * cos_term
            - w * sp.omega ** 2 * sin_term
        )

    return x2_ref, x2_ref_dot, x2_ref_ddot


def reference_signal_vec(
    t: np.ndarray, sp: SignalParams, d_max: float = 0.7
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized version of reference_signal — accepts an array of time points.

    Used in post-solve processing to replace the per-step Python loop.
    """
    t_eval  = np.minimum(t, sp.t_h)
    alpha   = np.pi / sp.t_r
    in_ramp = t_eval < sp.t_r
    cos_r   = np.cos(alpha * t_eval)
    sin_r   = np.sin(alpha * t_eval)
    w      = np.where(in_ramp, 0.5 * (1.0 - cos_r), 1.0)
    w_dot  = np.where(in_ramp, 0.5 * alpha * sin_r,        0.0)
    w_ddot = np.where(in_ramp, 0.5 * alpha ** 2 * cos_r,   0.0)

    arg     = sp.omega * t_eval + sp.phi
    sin_arg = np.sin(arg)
    cos_arg = np.cos(arg)
    x2_ref  = d_max / 2 + sp.A * w * sin_arg

    in_hold     = t >= sp.t_h
    x2_ref_dot  = np.where(in_hold, 0.0,
                           sp.A * (w_dot * sin_arg + w * sp.omega * cos_arg))
    x2_ref_ddot = np.where(in_hold, 0.0,
                           sp.A * (w_ddot * sin_arg
                                   + 2.0 * w_dot * sp.omega * cos_arg
                                   - w * sp.omega ** 2 * sin_arg))
    return x2_ref, x2_ref_dot, x2_ref_ddot


def dynamics(t: float, state: np.ndarray, sys: SystemParams, sig: SignalParams) -> np.ndarray:
    """ODE RHS passed to scipy solve_ivp (called at each integration step, scalar t).

    state = [x1, x1_dot, x2, x2_dot]
    """
    x2_ref, x2_ref_dot, _ = reference_signal(t, sig)
    return _ode_step(state, sys, x2_ref, x2_ref_dot)
