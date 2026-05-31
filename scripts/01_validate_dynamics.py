import sys
import os
import matplotlib.pyplot as plt
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dynamics import SystemParams, SignalParams
from src.simulator import rollout

def main():
    # Nominal parameters
    sys_params = SystemParams(
        m1=15.0,
        k1=1000.0,
        zeta1=0.05,
        k2=1000.0
    )
    
    # Zero command signal
    zero_sig = SignalParams(
        A=0.0,
        omega=10.0,
        phi=0.0,
        t_h=1.0,
        t_r=0.2,
        T=5.0
    )
    
    print("Testing zero command signal...")
    res_zero = rollout(sys_params, zero_sig, d_star=0.35)
    
    # Check if system stays at rest (x1 should be 0, x2 should be d_max/2 = 0.35)
    print(f"Final x1: {res_zero.x1[-1]:.4e} (expected 0.0)")
    print(f"Final x2: {res_zero.x2[-1]:.4f} (expected 0.35)")
    
    # Sinusoidal command signal
    step_sig = SignalParams(
        A=0.1,
        omega=8.2, # near resonance sqrt(1000/15) approx 8.16
        phi=0.0,
        t_h=2.0,
        t_r=0.1,
        T=8.0
    )
    
    print("Testing sinusoidal command...")
    res_step = rollout(sys_params, step_sig, d_star=0.85)
    
    plt.figure(figsize=(10, 8))
    
    plt.subplot(3, 1, 1)
    plt.plot(res_step.t, res_step.x2_ref, 'k--', label='x2_ref')
    plt.plot(res_step.t, res_step.x2, label='x2')
    plt.ylabel('Arm Extension (m)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(3, 1, 2)
    plt.plot(res_step.t, res_step.x1, label='x1')
    plt.plot(res_step.t, res_step.p, label='p (EE World)')
    plt.axhline(0.85, color='r', linestyle=':', label='Target d*')
    plt.ylabel('Position (m)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(3, 1, 3)
    plt.plot(res_step.t, res_step.p_dot, label='p_dot')
    plt.axhline(1.5, color='r', linestyle='--', alpha=0.5, label='v_max')
    plt.axhline(-1.5, color='r', linestyle='--', alpha=0.5)
    plt.ylabel('EE Velocity (m/s)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    os.makedirs('data', exist_ok=True)
    plt.savefig('data/01_validation_plot.png')
    print("Plot saved to data/01_validation_plot.png")

if __name__ == "__main__":
    main()
