import numpy as np
from skopt import gp_minimize
from skopt.space import Real
from .dynamics import SystemParams, SignalParams, coupled_modes
from .simulator import rollout, cost_minimal


def optimize_trajectory(
    sys: SystemParams,
    d_star: float,
    n_iterations: int = 100,
    n_init: int = 40,
    bounds: dict = None,
    fast: bool = False,
    print_every: int = 10,
) -> tuple[SignalParams, float, float, bool, list[dict]]:
    """Bayesian optimisation over (A, t_h, t_r, k2).

    k2 is a free BO parameter; omega_low is derived analytically from the
    coupled modes at each candidate k2. phi is fixed at -π.

    Returns: (best_sig, best_k2, best_cost, feasible, eval_log)
    """
    if bounds is None:
        # A_max computed at the nominal (k2=k1) operating point
        _omega_nom, _ = coupled_modes(sys.m1, sys.m2, sys.k1, sys.k1)
        A_max = float(min(
            1.5 / _omega_nom,         # velocity limit
            10.0 / _omega_nom ** 2,   # acceleration limit
            0.35,                     # d_max/2
        ))
        bounds = {
            'A':   (0.02, A_max),
            't_h': (1.0, 8.0),
            't_r': (0.05, 7.0),
            'k2':  (max(50.0, 0.2 * sys.k1), 2.0 * sys.k1),
        }

    keys          = ['A', 't_h', 't_r', 'k2']
    T_excess      = 1.0     # fixed hold time after commit
    phi_fixed     = -np.pi

    weights = {
        'w_reach':   50.0,  # j_reach ∈ [0, w_reach]
        'w_time':     0.5,  # j_time  ∈ [0, w_time] (encourages fast pump phase)
        'w_feas':    10.0,  # j_feas  ∈ [0, w_feas] (time-averaged, T-independent)
        'k_barrier':  3.0,
        't_h_max':    8.0,
    }

    eval_log: list[dict] = []
    call_count = 0
    n_total    = n_init + n_iterations

    def _run_one(x: list) -> float:
        nonlocal call_count
        p     = dict(zip(keys, x))
        k2    = float(p['k2'])
        T_tot = float(p['t_h'] + T_excess)

        # Derive drive frequency analytically from k2 — always excites ω_low
        omega_low, _ = coupled_modes(sys.m1, sys.m2, sys.k1, k2)

        curr_sys = SystemParams(
            m1=sys.m1, k1=sys.k1, k2=k2,
            zeta1=sys.zeta1, m2=sys.m2, zeta2=sys.zeta2,
        )
        sig = SignalParams(
            A=p['A'], omega=omega_low, phi=phi_fixed,
            t_h=p['t_h'], t_r=p['t_r'], T=T_tot,
        )
        res        = rollout(curr_sys, sig, d_star, fast=fast)
        c, metrics = cost_minimal(res, d_star, weights)

        log_row = {
            **{k: float(p[k]) for k in keys},
            'T_excess': T_excess,
            'phi':      phi_fixed,
            'omega':    omega_low,
            'T':        T_tot,
            'cost':     float(c),
            **metrics,
        }
        eval_log.append(log_row)

        call_count += 1
        if call_count % print_every == 0:
            b = min(eval_log, key=lambda r: r['cost'])
            print(
                f"  [{call_count:3d}/{n_total}] cost={b['cost']:.5f} | "
                f"reach={b.get('j_reach', 0):.4f}  "
                f"time={b.get('j_time', 0):.4f}  "
                f"feas={b.get('j_feas', 0):.4f}  "
                f"p_peak={b.get('p_peak', 0):.4f}  "
                f"t_h={b.get('t_h', 0):.2f}s"
            )

        return float(np.clip(c, -50.0, 500.0))

    space = [Real(bounds[k][0], bounds[k][1], name=k) for k in keys]

    # Physics-informed seeds: sweep 4 k2 fractions × 3 cycle counts × 2 t_r values = 24 points.
    # Each seed derives its own omega_low and amplitude so every initial point is
    # physically consistent (not just random corners of the search space).
    def _A_seed(omega: float) -> float:
        Q = 1.0 / (2.0 * sys.zeta1)
        return float(np.clip(min(
            1.5 / omega,
            10.0 / omega ** 2,
            0.7 / 2.0 * 0.85,
            (0.5 * sys.k1) / (Q * sys.m2 * omega ** 2) * 0.85,
        ), bounds['A'][0], bounds['A'][1]))

    seed_x0: list[list[float]] = []
    for frac in [0.25, 0.5, 1.0, 1.5]:
        k2_s    = float(np.clip(frac * sys.k1, *bounds['k2']))
        omega_s, _ = coupled_modes(sys.m1, sys.m2, sys.k1, k2_s)
        T_s     = 2 * np.pi / omega_s
        A_s     = _A_seed(omega_s)
        for n_cyc in [2, 4, 6]:
            t_h_s = float(np.clip(n_cyc * T_s, *bounds['t_h']))
            for t_r_s in [0.3, bounds['t_r'][1]]:
                seed_x0.append([A_s, t_h_s, t_r_s, k2_s])

    gp_minimize(
        func=_run_one,
        dimensions=space,
        acq_func="EI",
        n_calls=n_total,
        n_initial_points=n_init,
        x0=seed_x0,
        random_state=42,
    )

    best_idx = int(np.argmin([row['cost'] for row in eval_log]))
    best_row = eval_log[best_idx]
    best_k2  = float(best_row['k2'])

    best_sig = SignalParams(
        A=best_row['A'], omega=best_row['omega'], phi=phi_fixed,
        t_h=best_row['t_h'], t_r=best_row['t_r'],
        T=best_row['t_h'] + T_excess,
    )
    best_sys = SystemParams(
        m1=sys.m1, k1=sys.k1, k2=best_k2,
        zeta1=sys.zeta1, m2=sys.m2, zeta2=sys.zeta2,
    )

    # Final high-accuracy rollout to confirm feasibility
    final_res = rollout(best_sys, best_sig, d_star, fast=False)

    return best_sig, best_k2, float(best_row['cost']), final_res.feasible, eval_log
