import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dynamics import SystemParams, SignalParams
from src.simulator import rollout, cost_minimal

def main():
    # Fixed parameters
    d_star = 0.85
    sys = SystemParams(m1=15.0, k1=1000.0, zeta1=0.05, k2=2000.0)
    
    # Sweep ranges
    omegas = np.linspace(5.0, 12.0, 30)
    as_ = np.linspace(0.1, 0.35, 30)
    
    costs = np.zeros((len(as_), len(omegas)))
    feasibility = np.zeros((len(as_), len(omegas)))
    
    print("Sweeping (A, omega) landscape...")
    for i, a in enumerate(tqdm(as_)):
        for j, omega in enumerate(omegas):
            sig = SignalParams(
                A=a, omega=omega, phi=0.0,
                t_h=3.0, t_r=0.2, T=5.0
            )
            res = rollout(sys, sig, d_star)
            costs[i, j] = cost_minimal(res, d_star, {})[0]
            feasibility[i, j] = 1.0 if res.feasible else 0.0
            
    # Plotting
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.contourf(omegas, as_, np.log10(costs), levels=20)
    plt.colorbar(label='log10(Cost)')
    plt.xlabel('Omega (rad/s)')
    plt.ylabel('Amplitude A (m)')
    plt.title('Cost Landscape')
    
    plt.subplot(1, 2, 2)
    plt.contourf(omegas, as_, feasibility, levels=1)
    plt.colorbar(label='Feasible')
    plt.xlabel('Omega (rad/s)')
    plt.ylabel('Amplitude A (m)')
    plt.title('Feasibility Landscape')
    
    os.makedirs('data', exist_ok=True)
    plt.savefig('data/02_landscape_sweep.png')
    print("Landscape sweep saved to data/02_landscape_sweep.png")

if __name__ == "__main__":
    main()
