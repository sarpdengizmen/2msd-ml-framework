"""Single BO run, max-reach objective.

Instead of aiming for a fixed d* = 0.85, the BO maximizes the post-commit EE
apex (`p_catch`). Every evaluated trajectory is logged to a JSON dataset
intended as training data for a downstream NN that maps (system, d*) → params.
"""

import json
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dynamics import SystemParams
from src.optimization import optimize_trajectory
from src.simulator import rollout
from visualization.animate import animate_rollout


def main() -> None:
    # Nominal case (d_star is kept only for rollout signature compatibility — the
    # max_reach objective doesn't use it for scoring).
    d_star_nominal = 0.75
    sys_params = SystemParams(
        m1=30.0,
        k1=2000.0,
        zeta1=0.10,
    )

    print(
        f"Starting BO for m1 = {sys_params.m1}kg, k1 = {sys_params.k1}N/m "
        f"(k2 matched to k1 = {sys_params.k1}N/m)..."
    )

    best_sig, best_k2, best_cost, feasible, eval_log = optimize_trajectory(
        sys_params,
        d_star_nominal,
        n_iterations=120,
        n_init=20,
        fast=True,
        print_every=5,
    )

    print("\nBO Results:")
    print(f"  Best Cost:     {best_cost:.6f}")
    print(f"  Feasible:      {feasible}")
    print(f"  Optimal k2:    {best_k2:.2f}")
    print(f"  Signal Params: {best_sig}")

    # Persist the full eval dataset
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "03_eval_log_target.json")
    with open(log_path, "w") as f:
        json.dump(eval_log, f, indent=2)
    print(f"\nEval log ({len(eval_log)} rows) saved to {log_path}")

    feas_rows = [r for r in eval_log if r.get("feasible")]
    print(f"\nFeasible evaluations: {len(feas_rows)} / {len(eval_log)}")
    if feas_rows:
        peak_errs = np.array([abs(r["p_peak"] - d_star_nominal) for r in feas_rows])
        print(f"  Apex position error  min/median/max: "
              f"{peak_errs.min():.4f} / {np.median(peak_errs):.4f} / {peak_errs.max():.4f} m")
        if "v_peak" in feas_rows[0]:
            peak_vels = np.array([abs(r["v_peak"]) for r in feas_rows])
            print(f"  Velocity at apex     min/median/max: "
                  f"{peak_vels.min():.4f} / {np.median(peak_vels):.4f} / {peak_vels.max():.4f} m/s")
        if "x1_at_commit" in feas_rows[0]:
            x1_commits = np.array([r["x1_at_commit"] for r in feas_rows])
            print(f"  x1 at commit         min/median/max: "
                  f"{x1_commits.min():.4f} / {np.median(x1_commits):.4f} / {x1_commits.max():.4f} m")

    # Final rollout at full accuracy for the animation
    final_sys = SystemParams(
        m1=sys_params.m1,
        k1=sys_params.k1,
        zeta1=sys_params.zeta1,
        k2=best_k2,
    )
    result = rollout(final_sys, best_sig, d_star_nominal)

    save_path = os.path.join(out_dir, "03_bo_trajectory.mp4")
    animate_rollout(result, final_sys, d_star_nominal, save_path=save_path)
    print(f"Animation saved to {save_path}")


if __name__ == "__main__":
    main()
