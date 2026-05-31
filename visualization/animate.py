import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from src.dynamics import SystemParams, SignalParams
from src.simulator import RolloutResult

def animate_rollout(result: RolloutResult, sys: SystemParams, d_star: float,
                    save_path: str = None, realtime: bool = True):
    """
    Two-panel matplotlib animation of the 2MSD system.
    """
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(4, 2)

    # LEFT PANEL: Physical view
    ax_phys = fig.add_subplot(gs[:, 0])
    ax_phys.set_xlim(-0.2, 1.2)
    ax_phys.set_ylim(-0.5, 0.5)
    ax_phys.set_aspect('equal')
    ax_phys.grid(True, alpha=0.3)
    ax_phys.set_title("Physical System View")

    # RIGHT PANEL: Signal plots
    ax_ref = fig.add_subplot(gs[0, 1])
    ax_pos = fig.add_subplot(gs[1, 1])
    ax_vel = fig.add_subplot(gs[2, 1])
    ax_acc = fig.add_subplot(gs[3, 1])
    
    # Physical elements
    ground = ax_phys.axvline(x=-0.1, color='k', lw=3)
    base_rect = patches.Rectangle((0, -0.1), 0.1, 0.2, color='red', alpha=0.7, label='Base (m1)')
    ee_circle = patches.Circle((0, 0), 0.03, color='purple', label='EE (m2)')
    target_line = ax_phys.axvline(x=d_star, color='green', ls='--', label='Target')
    
    spring1, = ax_phys.plot([], [], 'k-', lw=1, alpha=0.5)
    spring2, = ax_phys.plot([], [], 'k-', lw=1, alpha=0.5)
    
    ax_phys.add_patch(base_rect)
    ax_phys.add_patch(ee_circle)
    ax_phys.legend(loc='upper right')
    
    # Signal plot lines
    line_ref, = ax_ref.plot([], [], 'k--', label='x2_ref')
    line_x2, = ax_ref.plot([], [], 'b-', label='x2')
    ax_ref.set_ylabel('Arm Ext (m)')
    ax_ref.legend(loc='upper right', fontsize='small')
    ax_ref.set_xlim(0, result.t[-1])
    ax_ref.set_ylim(0, 0.8)
    
    line_p, = ax_pos.plot([], [], 'g-', label='p (World)')
    ax_pos.axhline(d_star, color='r', ls=':', alpha=0.5)
    ax_pos.set_ylabel('EE World (m)')
    ax_pos.set_xlim(0, result.t[-1])
    ax_pos.set_ylim(-0.2, 1.2)
    
    # x2_dot: relative arm velocity
    x2_dot_max = float(np.max(np.abs(result.x2_dot)))
    line_v, = ax_vel.plot([], [], 'm-', label='x2_dot')
    ax_vel.axhline(1.5, color='r', ls='--', alpha=0.5, label='limit ±1.5 m/s')
    ax_vel.axhline(-1.5, color='r', ls='--', alpha=0.5)
    ax_vel.axhline(x2_dot_max, color='orange', ls=':', alpha=0.8,
                   label=f'max {x2_dot_max:.3f} m/s')
    ax_vel.axhline(-x2_dot_max, color='orange', ls=':', alpha=0.8)
    ax_vel.set_ylabel('x2_dot (m/s)')
    ax_vel.set_xlim(0, result.t[-1])
    vel_ylim = max(2.0, x2_dot_max * 1.2)
    ax_vel.set_ylim(-vel_ylim, vel_ylim)
    ax_vel.legend(loc='upper right', fontsize='small')

    # x2_ddot: relative arm acceleration
    x2_ddot_max = float(np.max(np.abs(result.x2_ddot)))
    line_a, = ax_acc.plot([], [], 'c-', label='x2_ddot')
    ax_acc.axhline(10.0, color='r', ls='--', alpha=0.5, label='limit ±10 m/s²')
    ax_acc.axhline(-10.0, color='r', ls='--', alpha=0.5)
    ax_acc.axhline(x2_ddot_max, color='orange', ls=':', alpha=0.8,
                   label=f'max {x2_ddot_max:.2f} m/s²')
    ax_acc.axhline(-x2_ddot_max, color='orange', ls=':', alpha=0.8)
    ax_acc.set_ylabel('x2_ddot (m/s²)')
    ax_acc.set_xlabel('Time (s)')
    ax_acc.set_xlim(0, result.t[-1])
    acc_ylim = max(12.0, x2_ddot_max * 1.2)
    ax_acc.set_ylim(-acc_ylim, acc_ylim)
    ax_acc.legend(loc='upper right', fontsize='small')

    time_text = ax_phys.text(0.05, 0.95, '', transform=ax_phys.transAxes)

    # Vertical cursors
    v_cursor_ref = ax_ref.axvline(x=0, color='r', alpha=0.5)
    v_cursor_pos = ax_pos.axvline(x=0, color='r', alpha=0.5)
    v_cursor_vel = ax_vel.axvline(x=0, color='r', alpha=0.5)
    v_cursor_acc = ax_acc.axvline(x=0, color='r', alpha=0.5)

    def init():
        base_rect.set_x(0)
        ee_circle.center = (0, 0)
        return base_rect, ee_circle

    def update(frame):
        curr_t = result.t[frame]
        x1 = result.x1[frame]
        x2 = result.x2[frame]
        p = result.p[frame]
        
        # Update physical
        base_rect.set_x(x1 - 0.05)
        ee_circle.center = (p, 0)
        
        # Spring 1: ground to base
        s1_x = np.linspace(-0.1, x1 - 0.05, 20)
        s1_y = 0.05 * np.sin(np.linspace(0, 4*np.pi, 20))
        spring1.set_data(s1_x, s1_y)
        
        # Spring 2: base to EE
        s2_x = np.linspace(x1 + 0.05, p, 20)
        s2_y = 0.05 * np.sin(np.linspace(0, 4*np.pi, 20))
        spring2.set_data(s2_x, s2_y)
        
        # Update signals
        line_ref.set_data(result.t[:frame], result.x2_ref[:frame])
        line_x2.set_data(result.t[:frame], result.x2[:frame])
        line_p.set_data(result.t[:frame], result.p[:frame])
        line_v.set_data(result.t[:frame], result.x2_dot[:frame])
        line_a.set_data(result.t[:frame], result.x2_ddot[:frame])

        v_cursor_ref.set_xdata([curr_t])
        v_cursor_pos.set_xdata([curr_t])
        v_cursor_vel.set_xdata([curr_t])
        v_cursor_acc.set_xdata([curr_t])

        time_text.set_text(f"Time: {curr_t:.2f}s")

        return (base_rect, ee_circle, spring1, spring2,
                line_ref, line_x2, line_p, line_v, line_a,
                v_cursor_ref, v_cursor_pos, v_cursor_vel, v_cursor_acc,
                time_text)

    # Skip frames to speed up animation if needed
    fps = 30
    dt_sim = result.t[1] - result.t[0]
    step = int(1.0 / (fps * dt_sim))
    if step < 1: step = 1
    
    frames = range(0, len(result.t), step)
    
    ani = FuncAnimation(fig, update, frames=frames, init_func=init, blit=True, interval=1000/fps)
    
    plt.tight_layout()
    if save_path:
        print(f"Saving animation to {save_path}...")
        ani.save(save_path, writer='ffmpeg', fps=fps)
    else:
        plt.show()

    return ani
