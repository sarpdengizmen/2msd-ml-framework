import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass
from .dynamics import SystemParams, SignalParams, dynamics, reference_signal_vec

# Physical limits of the robot — used by rollout (constraint checking) and cost_minimal.
# Defined once here so changes propagate everywhere automatically.
_X_MAX = 0.5    # base travel limit (m)
_D_MAX = 0.7    # max arm extension (m)
_V_LIM = 1.5    # arm velocity limit (m/s)
_A_LIM = 10.0   # arm acceleration limit (m/s²)


@dataclass
class RolloutResult:
    """Full trajectory output from a single rollout simulation."""
    t: np.ndarray
    x1: np.ndarray       # base position
    x1_dot: np.ndarray
    x1_ddot: np.ndarray
    x2: np.ndarray       # arm extension
    x2_dot: np.ndarray
    x2_ddot: np.ndarray
    p: np.ndarray        # world EE position = x1 + x2
    p_dot: np.ndarray
    p_ddot: np.ndarray
    x2_ref: np.ndarray   # reference signal fed to impedance controller
    feasible: bool       # True if all constraints satisfied throughout
    terminal_error: float    # |p(T) - d_star|
    terminal_velocity: float # |ṗ(T)|
    t_h: float           # hold time (commit instant)


def rollout(
    sys: SystemParams,
    sig: SignalParams,
    d_star: float,
    dt: float = 1e-3,
    fast: bool = False,
) -> RolloutResult:
    """Simulate the trajectory from rest. Returns a RolloutResult.

    fast=True: swaps DOP853/rtol=1e-8 → RK45/rtol=1e-5 and coarser dt.
    ~3-5× faster with negligible effect on cost-landscape shape — useful
    for BO debugging where wall-clock matters more than 5th-digit accuracy.
    """
    if fast:
        dt = max(dt, 2e-3)
        method, rtol, atol = 'RK45', 1e-5, 1e-7
    else:
        method, rtol, atol = 'DOP853', 1e-8, 1e-10

    t_eval = np.linspace(0.0, sig.T, int(sig.T / dt) + 1)
    x0     = np.array([0.0, 0.0, _D_MAX / 2, 0.0])   # start at rest, arm at centre

    sol = solve_ivp(
        dynamics, (0.0, sig.T), x0,
        t_eval=t_eval, args=(sys, sig),
        method=method, rtol=rtol, atol=atol,
    )

    t      = sol.t
    x1     = sol.y[0];  x1_dot = sol.y[1]
    x2     = sol.y[2];  x2_dot = sol.y[3]
    p      = x1 + x2
    p_dot  = x1_dot + x2_dot

    # Reconstruct accelerations from solved state — vectorised, no per-step loop.
    c1 = 2.0 * sys.zeta1 * np.sqrt(sys.k1 * sys.m1)
    c2 = 2.0 * sys.zeta2 * np.sqrt(sys.k2 * sys.m2)
    x2_ref_vals, x2_ref_dot_vals, _ = reference_signal_vec(t, sig, _D_MAX)
    force_arm_vec = sys.k2 * (x2_ref_vals - x2) + c2 * (x2_ref_dot_vals - x2_dot)
    x1_ddot = (-c1 * x1_dot - sys.k1 * x1 - force_arm_vec) / sys.m1
    x2_ddot = force_arm_vec / sys.m2 - x1_ddot
    p_ddot  = x1_ddot + x2_ddot

    # Constraint checks (arm kinematics only; base has no velocity/accel limit)
    feasible = bool(
        np.all(np.abs(x1) <= _X_MAX) and
        np.all((x2 >= 0) & (x2 <= _D_MAX)) and
        np.all(np.abs(x2_dot) <= _V_LIM) and
        np.all(np.abs(x2_ddot) <= _A_LIM)
    )

    return RolloutResult(
        t=t, x1=x1, x1_dot=x1_dot, x1_ddot=x1_ddot,
        x2=x2, x2_dot=x2_dot, x2_ddot=x2_ddot,
        p=p, p_dot=p_dot, p_ddot=p_ddot, x2_ref=x2_ref_vals,
        feasible=feasible,
        terminal_error=float(np.abs(p[-1] - d_star)),
        terminal_velocity=float(np.abs(p_dot[-1])),
        t_h=sig.t_h,
    )


def _post_horizon_peak(result: RolloutResult) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (p_post, p_dot_post, t_post, peak_idx) for the post-commit window.

    Looks only after t_h (the commit instant). If no time points exist after t_h
    (shouldn't happen in practice), falls back to the full trajectory.
    This apex is where the EE is at its highest catchable point.
    """
    mask = result.t >= result.t_h
    if not np.any(mask):
        mask = np.ones_like(result.t, dtype=bool)
    idx = int(np.argmax(result.p[mask]))
    return result.p[mask], result.p_dot[mask], result.t[mask], idx


def cost_minimal(result: RolloutResult, d_star: float, weights: dict) -> tuple[float, dict]:
    """Two-term cost: reach error + constraint violation.

    Designed to be simple and well-scaled for BO:
      j_reach  ∈ [0, w_reach] — symmetric normalised error (p_peak − d*)/d*
      j_time   ∈ [0, w_time]  — penalise long pump phase (encourages fast reach)
      j_feas   ∈ [0, w_feas]  — time-averaged exponential barrier (T-independent)

    The barrier b(v) = expm1(k·relu(v)) is zero inside the feasible region
    and exponentially steep outside, giving the BO a smooth gradient to follow.
    """
    T_end = float(result.t[-1])

    p_post, p_dot_post, t_post, peak_idx = _post_horizon_peak(result)
    p_peak = float(p_post[peak_idx])
    t_peak = float(t_post[peak_idx])

    w_reach = weights.get("w_reach",   10.0)
    w_time  = weights.get("w_time",     2.0)
    w_feas  = weights.get("w_feas",    20.0)
    k       = weights.get("k_barrier",  6.0)
    t_h_max = weights.get("t_h_max",    8.0)

    j_reach = w_reach * ((p_peak - d_star) / d_star) ** 2
    j_time  = w_time  * (result.t_h / t_h_max)

    def bar(v: np.ndarray) -> np.ndarray:
        return np.expm1(k * np.maximum(0.0, v))

    viol = (
        bar(np.abs(result.x1)     / _X_MAX - 1.0) +
        bar(-result.x2            / _D_MAX) +
        bar(result.x2             / _D_MAX - 1.0) +
        bar(np.abs(result.x2_dot) / _V_LIM - 1.0) +
        bar(np.abs(result.x2_ddot)/ _A_LIM - 1.0)
    )
    j_feas = w_feas * float(np.trapz(viol, result.t)) / T_end

    total = j_reach + j_time + j_feas
    metrics: dict = {
        "p_peak":   p_peak,
        "t_peak":   t_peak,
        "t_h":      float(result.t_h),
        "feasible": bool(result.feasible),
        "j_reach":  float(j_reach),
        "j_time":   float(j_time),
        "j_feas":   float(j_feas),
    }
    return float(total), metrics
