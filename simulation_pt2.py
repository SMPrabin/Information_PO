import numpy as np
import matplotlib.pyplot as plt
import csv
import os
from scipy.integrate import odeint

# Import shared metrics from pt1
from simulation_pt1 import (
    fisher_rao_distance, gini_coefficient, nakamoto_coefficient,
    herfindahl_index, shannon_entropy, max_stake_fraction,
    simplex_to_sphere
)

os.makedirs('output', exist_ok=True)
os.makedirs('output/csv', exist_ok=True)

# ---------------------------------------------------------------------------
# Section 5: Jacobi Fields & Dynamical Stability
# ---------------------------------------------------------------------------

def compute_jacobi_field_evolution():
    """
    Simulates the Geodesic Deviation Equation from Section 6.1:
      D^2 J / dt^2 + Riem(J, gamma_dot) gamma_dot = 0

    Simplified for constant sectional curvature K:
      d^2 J/dt^2 + K*J = 0

    Three regimes per Section 6.2:
      K > 0 (Spherical): Oscillatory -> stable but centralized
      K < 0 (Hyperbolic): Exponential divergence -> Lyapunov instability
      K = 0 (Flat): Linear drift -> neutral
    """
    t = np.linspace(0, 50, 500)

    K_spherical = 0.05
    K_hyperbolic = -0.02
    K_flat = 0.0

    # Additional: mixed curvature regime (Goldilocks from Section 6.2)
    K_goldilocks = 0.01  # Slightly positive - bounded but not too tight

    J0 = 1.0   # Initial shock magnitude
    v0 = 0.0   # Initial deviation velocity

    def jacobi_eq(y, t, K):
        J, dJ = y
        return [dJ, -K * J]

    J_sph = odeint(jacobi_eq, [J0, v0], t, args=(K_spherical,))[:, 0]
    J_hyp = odeint(jacobi_eq, [J0, v0], t, args=(K_hyperbolic,))[:, 0]
    J_flt = odeint(jacobi_eq, [J0, v0], t, args=(K_flat,))[:, 0]
    J_gld = odeint(jacobi_eq, [J0, v0], t, args=(K_goldilocks,))[:, 0]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Full Jacobi field evolution
    ax = axes[0]
    ax.plot(t, J_sph, label=f'Positive K={K_spherical} (Spherical)\nOscillatory / Bounded',
            color='blue', lw=2)
    ax.plot(t, J_hyp, label=f'Negative K={K_hyperbolic} (Hyperbolic)\nExponential Divergence',
            color='red', lw=2)
    ax.plot(t, J_flt, label=f'Zero K={K_flat} (Flat)\nLinear Drift',
            color='green', lw=2, linestyle='--')
    ax.plot(t, J_gld, label=f'"Goldilocks" K={K_goldilocks}\nBounded with Slow Oscillation',
            color='orange', lw=2, linestyle='-.')

    ax.set_title('Jacobi Field Evolution: Network Response to a Price Shock', fontsize=13)
    ax.set_xlabel('Time after shock', fontsize=11)
    ax.set_ylabel(r'Perturbation Amplitude $J(t)$', fontsize=11)
    ax.axhline(0, color='black', lw=0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_ylim(-5, 15)

    # Right: Energy of perturbation (J^2 + (dJ/dt)^2 / |K|) as stability measure
    ax2 = axes[1]
    # Compute dJ/dt numerically
    dJ_sph = np.gradient(J_sph, t)
    dJ_hyp = np.gradient(J_hyp, t)
    dJ_flt = np.gradient(J_flt, t)

    energy_sph = J_sph**2 + dJ_sph**2 / max(abs(K_spherical), 1e-6)
    energy_hyp = J_hyp**2 + dJ_hyp**2 / max(abs(K_hyperbolic), 1e-6)
    energy_flt = J_flt**2 + dJ_flt**2 + 1e-6  # offset for log scale

    ax2.semilogy(t, energy_sph, label='Spherical (Bounded Energy)', color='blue', lw=2)
    ax2.semilogy(t, energy_hyp, label='Hyperbolic (Diverging Energy)', color='red', lw=2)
    ax2.semilogy(t, energy_flt, label='Flat (Linear Growth)', color='green', lw=2, linestyle='--')

    ax2.set_title('Perturbation Energy: Stability Diagnostic', fontsize=13)
    ax2.set_xlabel('Time after shock', fontsize=11)
    ax2.set_ylabel(r'Perturbation Energy $E(t)$', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('output/09_jacobi_fields.png', dpi=300)
    plt.close()

    # CSV: time series of Jacobi field evolution
    rows = []
    for i in range(len(t)):
        rows.append({
            'Time': f"{t[i]:.2f}",
            'J_Spherical_K0.05': f"{J_sph[i]:.6f}",
            'J_Hyperbolic_K-0.02': f"{J_hyp[i]:.6f}",
            'J_Flat_K0': f"{J_flt[i]:.6f}",
            'J_Goldilocks_K0.01': f"{J_gld[i]:.6f}",
            'Energy_Spherical': f"{energy_sph[i]:.6f}",
            'Energy_Hyperbolic': f"{energy_hyp[i]:.6f}",
        })
    with open('output/csv/09_jacobi_fields.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/09_jacobi_fields.csv")


# ---------------------------------------------------------------------------
# Section 6: Natural Gradient Descent vs Euclidean Governance
# ---------------------------------------------------------------------------

def simulate_ngd_vs_sgd():
    """
    Compares Standard Gradient Descent (Euclidean, Section 7.1) with
    Natural Gradient Descent (Information-Geometric, Section 7.2).

    NGD update: theta_{t+1} = theta_t - eta * G^{-1}(theta_t) * grad L(theta_t)
    where G^{-1}_ij = delta_ij * theta_i for the categorical FIM.

    Key insight: NGD has invariance to reparameterization, adaptive step size,
    and faster convergence.
    """
    target = np.array([0.333, 0.333, 0.334])
    theta_start = np.array([0.90, 0.05, 0.05])

    steps = 150
    lr_sgd = 0.05
    lr_ngd = 0.2  # NGD can use larger lr due to preconditioning

    theta_sgd = theta_start.copy()
    theta_ngd = theta_start.copy()

    history_sgd = []
    history_ngd = []

    for _ in range(steps):
        history_sgd.append(theta_sgd.copy())
        history_ngd.append(theta_ngd.copy())

        # Standard gradient: dL/dtheta = theta - target
        grad = theta_sgd - target
        theta_sgd = theta_sgd - lr_sgd * grad
        theta_sgd = np.clip(theta_sgd, 0.001, 0.999)
        theta_sgd /= np.sum(theta_sgd)

        # Natural gradient: G^{-1} * grad = theta_i * (theta_i - target_i)
        grad_ngd = theta_ngd * (theta_ngd - target)
        theta_ngd = theta_ngd - lr_ngd * grad_ngd
        theta_ngd = np.clip(theta_ngd, 0.001, 0.999)
        theta_ngd /= np.sum(theta_ngd)

    hist_sgd = np.array(history_sgd)
    hist_ngd = np.array(history_ngd)

    # Compute errors using multiple metrics
    err_fr_sgd = [fisher_rao_distance(s, target) for s in hist_sgd]
    err_fr_ngd = [fisher_rao_distance(n, target) for n in hist_ngd]
    err_euc_sgd = [np.linalg.norm(s - target) for s in hist_sgd]
    err_euc_ngd = [np.linalg.norm(n - target) for n in hist_ngd]

    # Traditional metrics over time
    gini_sgd = [gini_coefficient(s) for s in hist_sgd]
    gini_ngd = [gini_coefficient(n) for n in hist_ngd]
    entropy_sgd = [shannon_entropy(s) for s in hist_sgd]
    entropy_ngd = [shannon_entropy(n) for n in hist_ngd]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Top-left: Fisher-Rao error convergence
    ax = axes[0, 0]
    ax.plot(range(steps), err_fr_sgd, label='Euclidean GD (SGD)', lw=2, color='red')
    ax.plot(range(steps), err_fr_ngd, label='Natural GD (NGD)', lw=2, color='green')
    ax.set_title('Convergence: Fisher-Rao Error to Target', fontsize=12)
    ax.set_ylabel('Fisher-Rao Distance to Target')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    # Top-right: Euclidean error convergence
    ax = axes[0, 1]
    ax.plot(range(steps), err_euc_sgd, label='Euclidean GD (SGD)', lw=2, color='red')
    ax.plot(range(steps), err_euc_ngd, label='Natural GD (NGD)', lw=2, color='green')
    ax.set_title('Convergence: Euclidean Error to Target', fontsize=12)
    ax.set_ylabel('Euclidean Distance to Target')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    # Bottom-left: Gini coefficient evolution
    ax = axes[1, 0]
    ax.plot(range(steps), gini_sgd, label='SGD Path (Gini)', lw=2, color='red', linestyle='--')
    ax.plot(range(steps), gini_ngd, label='NGD Path (Gini)', lw=2, color='green', linestyle='--')
    ax.axhline(y=gini_coefficient(target), color='black', linestyle=':', label='Target Gini')
    ax.set_xlabel('Governance Epochs')
    ax.set_ylabel('Gini Coefficient')
    ax.set_title('Gini Coefficient During Optimization', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    # Bottom-right: Stake trajectory comparison
    ax = axes[1, 1]
    ax.plot(range(steps), hist_sgd[:, 0], label='SGD: Validator 1', lw=1.5, color='red')
    ax.plot(range(steps), hist_sgd[:, 1], label='SGD: Validator 2', lw=1.5, color='red', linestyle='--')
    ax.plot(range(steps), hist_ngd[:, 0], label='NGD: Validator 1', lw=1.5, color='green')
    ax.plot(range(steps), hist_ngd[:, 1], label='NGD: Validator 2', lw=1.5, color='green', linestyle='--')
    ax.axhline(y=1/3, color='black', linestyle=':', alpha=0.5, label='Target (1/3)')
    ax.set_xlabel('Governance Epochs')
    ax.set_ylabel('Stake Fraction')
    ax.set_title('Validator Stake Trajectories: SGD vs NGD', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    plt.suptitle('Natural Gradient Governance: NGD Converges Faster with Less Oscillation',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig('output/10_ngd_vs_sgd_convergence.png', dpi=300, bbox_inches='tight')
    plt.close()

    # CSV: epoch-by-epoch comparison
    rows = []
    for i in range(steps):
        rows.append({
            'Epoch': i,
            'SGD_theta1': f"{hist_sgd[i,0]:.6f}",
            'SGD_theta2': f"{hist_sgd[i,1]:.6f}",
            'SGD_theta3': f"{hist_sgd[i,2]:.6f}",
            'NGD_theta1': f"{hist_ngd[i,0]:.6f}",
            'NGD_theta2': f"{hist_ngd[i,1]:.6f}",
            'NGD_theta3': f"{hist_ngd[i,2]:.6f}",
            'SGD_FR_Error': f"{err_fr_sgd[i]:.6f}",
            'NGD_FR_Error': f"{err_fr_ngd[i]:.6f}",
            'SGD_Euc_Error': f"{err_euc_sgd[i]:.6f}",
            'NGD_Euc_Error': f"{err_euc_ngd[i]:.6f}",
            'SGD_Gini': f"{gini_sgd[i]:.4f}",
            'NGD_Gini': f"{gini_ngd[i]:.4f}",
            'SGD_Shannon_Entropy': f"{entropy_sgd[i]:.4f}",
            'NGD_Shannon_Entropy': f"{entropy_ngd[i]:.4f}",
        })
    with open('output/csv/10_ngd_vs_sgd.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/10_ngd_vs_sgd.csv")


def simulate_replicator_dynamics():
    """
    Simulates Replicator Dynamics from Section 7.3:
      dx_i/dt = x_i (f_i(x) - f_bar(x))

    This is mathematically equivalent to Natural Gradient Flow on the simplex
    with respect to the Shahshahani metric (a Fisher metric variant).
    """
    def fitness(x):
        """Fitness: economies of scale + oscillatory component."""
        return x * 1.05 + 0.1 * np.sin(10 * x)

    def replicator(x, t):
        f = fitness(x)
        avg_f = np.sum(x * f)
        return x * (f - avg_f)

    t = np.linspace(0, 20, 300)
    x0 = np.array([0.4, 0.35, 0.25])

    x_t = odeint(replicator, x0, t)
    x_t = x_t / np.sum(x_t, axis=1)[:, np.newaxis]

    # Compute metrics over time
    uniform = np.array([1/3, 1/3, 1/3])
    fr_dists = [fisher_rao_distance(x_t[i], uniform) for i in range(len(t))]
    hhi_vals = [herfindahl_index(x_t[i]) for i in range(len(t))]
    gini_vals = [gini_coefficient(x_t[i]) for i in range(len(t))]
    entropy_vals = [shannon_entropy(x_t[i]) for i in range(len(t))]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Top-left: Stake evolution
    ax = axes[0, 0]
    ax.plot(t, x_t[:, 0], label='Validator 1 (largest)', lw=2, color='#E74C3C')
    ax.plot(t, x_t[:, 1], label='Validator 2 (mid)', lw=2, color='#3498DB')
    ax.plot(t, x_t[:, 2], label='Validator 3 (smallest)', lw=2, color='#2ECC71')
    ax.axhline(y=1/3, color='black', linestyle=':', alpha=0.4, label='Equal share (1/3)')
    ax.set_title('Replicator Dynamics: Stake Evolution', fontsize=12)
    ax.set_ylabel('Stake Fraction')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Top-right: Fisher-Rao distance
    ax = axes[0, 1]
    ax.plot(t, fr_dists, lw=2.5, color='purple', label='Fisher-Rao to Uniform')
    ax.set_title('Fisher-Rao Centralization Over Time', fontsize=12)
    ax.set_ylabel('FR Distance')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Bottom-left: Traditional metrics
    ax = axes[1, 0]
    ax.plot(t, gini_vals, label='Gini', lw=2, color='#E74C3C')
    ax.plot(t, hhi_vals, label='HHI', lw=2, color='#3498DB')
    ax.set_xlabel('Time')
    ax.set_ylabel('Metric Value')
    ax.set_title('Traditional PoS Metrics Under Replicator Dynamics', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Bottom-right: Entropy
    ax = axes[1, 1]
    ax.plot(t, entropy_vals, lw=2.5, color='#9B59B6', label='Shannon Entropy')
    ax.set_xlabel('Time')
    ax.set_ylabel('Entropy')
    ax.set_title('Shannon Entropy (Decentralization Proxy)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    plt.suptitle('Evolutionary Game Theory: Replicator Dynamics = Natural Gradient Flow',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig('output/11_replicator_dynamics.png', dpi=300, bbox_inches='tight')
    plt.close()

    # CSV
    rows = []
    for i in range(len(t)):
        rows.append({
            'Time': f"{t[i]:.3f}",
            'Validator_1_Stake': f"{x_t[i,0]:.6f}",
            'Validator_2_Stake': f"{x_t[i,1]:.6f}",
            'Validator_3_Stake': f"{x_t[i,2]:.6f}",
            'Fisher_Rao_to_Uniform': f"{fr_dists[i]:.6f}",
            'Gini': f"{gini_vals[i]:.4f}",
            'HHI': f"{hhi_vals[i]:.6f}",
            'Shannon_Entropy': f"{entropy_vals[i]:.4f}",
        })
    with open('output/csv/11_replicator_dynamics.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/11_replicator_dynamics.csv")


# ---------------------------------------------------------------------------
# Section 8: Full Network Evolution Scenario
# ---------------------------------------------------------------------------

def run_full_network_simulation():
    """
    Full 10-validator network over 500 epochs with:
      - Compounding rewards with MEV advantage (rich-get-richer)
      - Random slashing event at epoch 250
      - Market panic / small validator exit
      - Gradual recovery phase

    Tracks BOTH information-geometric AND traditional PoS metrics at every epoch,
    saving a comprehensive CSV for comparison.
    """
    N = 10
    epochs = 500

    np.random.seed(123)
    stake_raw = np.random.lognormal(mean=0, sigma=1.0, size=N)
    stake_hist = np.zeros((epochs, N))

    uniform = np.ones(N) / N

    # Information-Geometric metrics
    fr_dist_hist = np.zeros(epochs)
    curvature_proxy_hist = np.zeros(epochs)
    fim_trace_hist = np.zeros(epochs)

    # Traditional metrics
    gini_hist = np.zeros(epochs)
    hhi_hist = np.zeros(epochs)
    entropy_hist = np.zeros(epochs)
    nakamoto_hist = np.zeros(epochs)
    max_stake_hist = np.zeros(epochs)

    # Euclidean distance for comparison
    euc_dist_hist = np.zeros(epochs)

    for t in range(epochs):
        theta = stake_raw / np.sum(stake_raw)
        stake_hist[t] = theta

        # --- Information-Geometric Metrics ---
        fr_dist_hist[t] = fisher_rao_distance(theta, uniform)
        curvature_proxy_hist[t] = herfindahl_index(theta)  # HHI as curvature proxy
        fim_trace_hist[t] = np.sum(1.0 / (theta + 1e-10))

        # --- Traditional PoS Metrics ---
        gini_hist[t] = gini_coefficient(theta)
        hhi_hist[t] = herfindahl_index(theta)
        entropy_hist[t] = shannon_entropy(theta)
        nakamoto_hist[t] = nakamoto_coefficient(theta)
        max_stake_hist[t] = max_stake_fraction(theta)
        euc_dist_hist[t] = np.linalg.norm(theta - uniform)

        # --- Evolution Mechanics ---
        # 1. Compounding rewards (rich get richer via MEV advantage)
        rewards = theta * (1.0 + 0.05 * theta)

        # 2. Random variation
        noise = np.random.normal(0, 0.001 * theta, N)

        stake_raw = stake_raw + rewards + noise

        # 3. Major slashing event at epoch 250
        if t == 250:
            stake_raw[0] *= 0.1   # 90% slash on largest validator
            stake_raw[5:] *= 0.5  # Small validators panic-unstake

        # 4. Gradual recovery (new delegators enter after epoch 350)
        if 350 <= t <= 450:
            # New stake enters toward medium validators
            mid_validators = np.argsort(theta)[3:7]
            stake_raw[mid_validators] += 0.02

        stake_raw = np.clip(stake_raw, 1e-5, None)

    # =========================================================
    # Plot: Full Dashboard (3 rows x 2 cols)
    # =========================================================
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))

    # (0,0): Stake distribution stacked area
    ax = axes[0, 0]
    ax.stackplot(range(epochs), stake_hist.T,
                 labels=[f'Val {i}' for i in range(N)], alpha=0.8)
    ax.set_title('Stake Distribution Over Time (N=10)', fontsize=12)
    ax.set_ylabel('Stake Fraction')
    ax.axvline(x=250, color='red', linestyle='--', lw=2, label='Slashing Shock')
    ax.axvline(x=350, color='green', linestyle='--', lw=1, alpha=0.7, label='Recovery Start')

    # (0,1): Fisher-Rao vs Euclidean distance
    ax = axes[0, 1]
    ax.plot(range(epochs), fr_dist_hist, color='purple', lw=2.5, label='Fisher-Rao Distance')
    ax.plot(range(epochs), euc_dist_hist, color='teal', lw=2, linestyle='--', label='Euclidean Distance')
    ax.axvline(x=250, color='red', linestyle='--', lw=1)
    ax.set_title('Centralization: Fisher-Rao vs Euclidean Distance to Uniform', fontsize=12)
    ax.set_ylabel('Distance')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (1,0): HHI and Gini
    ax = axes[1, 0]
    ax.plot(range(epochs), hhi_hist, color='orange', lw=2, label='HHI')
    ax.plot(range(epochs), gini_hist, color='#E74C3C', lw=2, label='Gini')
    ax.axvline(x=250, color='red', linestyle='--', lw=1)
    ax.axhline(y=1/N, color='green', linestyle=':', alpha=0.5, label=f'HHI Perfect Decentralization (1/{N})')
    ax.set_title('Traditional Metrics: HHI & Gini Coefficient', fontsize=12)
    ax.set_ylabel('Metric Value')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (1,1): Shannon Entropy
    ax = axes[1, 1]
    ax.plot(range(epochs), entropy_hist, color='#9B59B6', lw=2.5, label='Shannon Entropy')
    ax.axvline(x=250, color='red', linestyle='--', lw=1)
    ax.axhline(y=np.log(N), color='green', linestyle=':', alpha=0.5, label=f'Max Entropy (ln {N})')
    ax.set_title('Shannon Entropy (Traditional Decentralization Proxy)', fontsize=12)
    ax.set_ylabel('Entropy')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (2,0): Nakamoto Coefficient
    ax = axes[2, 0]
    ax.step(range(epochs), nakamoto_hist, color='#F39C12', lw=2.5, label='Nakamoto Coefficient', where='mid')
    ax.axvline(x=250, color='red', linestyle='--', lw=1)
    ax.set_xlabel('Epoch')
    ax.set_title('Nakamoto Coefficient (Discrete / Lagging Indicator)', fontsize=12)
    ax.set_ylabel('Nakamoto Coefficient')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (2,1): FIM Trace (geometric sensitivity)
    ax = axes[2, 1]
    ax.plot(range(epochs), fim_trace_hist, color='red', lw=2, label=r'FIM Trace $\sum 1/\theta_i$')
    ax.axvline(x=250, color='red', linestyle='--', lw=1)
    ax.set_xlabel('Epoch')
    ax.set_title(r'Fisher Information Metric Trace (Geometric Sensitivity)', fontsize=12)
    ax.set_ylabel('FIM Trace')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Full Network Simulation: Information-Geometric vs Traditional PoS Metrics\n'
                 '10 Validators, 500 Epochs, Slashing at Epoch 250, Recovery at Epoch 350',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('output/13_full_simulation_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()

    # =========================================================
    # CSV: Comprehensive epoch-by-epoch data
    # =========================================================
    rows = []
    for t in range(epochs):
        row = {
            'Epoch': t,
        }
        # Per-validator stakes
        for v in range(N):
            row[f'Validator_{v}_Stake'] = f"{stake_hist[t, v]:.6f}"

        # Information-Geometric Metrics
        row['Fisher_Rao_Distance_to_Uniform'] = f"{fr_dist_hist[t]:.6f}"
        row['Euclidean_Distance_to_Uniform'] = f"{euc_dist_hist[t]:.6f}"
        row['FIM_Trace'] = f"{fim_trace_hist[t]:.4f}"
        row['Curvature_Proxy_HHI'] = f"{curvature_proxy_hist[t]:.6f}"

        # Traditional PoS Metrics
        row['Gini_Coefficient'] = f"{gini_hist[t]:.4f}"
        row['HHI'] = f"{hhi_hist[t]:.6f}"
        row['Shannon_Entropy'] = f"{entropy_hist[t]:.4f}"
        row['Nakamoto_Coefficient'] = int(nakamoto_hist[t])
        row['Max_Stake_Fraction'] = f"{max_stake_hist[t]:.4f}"

        # Event markers
        if t == 250:
            row['Event'] = 'SLASHING_SHOCK'
        elif t == 350:
            row['Event'] = 'RECOVERY_START'
        else:
            row['Event'] = ''

        rows.append(row)

    with open('output/csv/13_full_simulation.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/13_full_simulation.csv")

    # =========================================================
    # Summary text file
    # =========================================================
    with open('output/simulation_results.txt', 'w') as f:
        f.write("Information Geometry for Proof-of-Stake - Simulation Results\n")
        f.write("=" * 65 + "\n\n")
        f.write("OUTPUTS GENERATED\n")
        f.write("-" * 40 + "\n")
        f.write("Plots (output/*.png):\n")
        f.write("  01: Fisher Metric Weights over 3-Validator Simplex\n")
        f.write("  02: Whale Shift vs Sybil Death (all distance metrics)\n")
        f.write("  03: Spherical Isometry Mapping (simplex -> sphere)\n")
        f.write("  05: Metric Comparison Dashboard (Info-Geo vs Traditional)\n")
        f.write("  06: M_risk Heatmap (Geodesic Distance to C_33%)\n")
        f.write("  07: Curvature Thermometer\n")
        f.write("  08: Phase Transition Detection (6-panel dashboard)\n")
        f.write("  09: Jacobi Fields (shock response under curvature regimes)\n")
        f.write("  10: NGD vs SGD Governance Optimization\n")
        f.write("  11: Replicator Dynamics (Natural Gradient Flow)\n")
        f.write("  12: Metric Comparison Dashboard (copy of 05)\n")
        f.write("  13: Full Network Simulation Dashboard (6-panel)\n\n")
        f.write("CSV Data (output/csv/*.csv):\n")
        f.write("  Each CSV contains both Information-Geometric and Traditional\n")
        f.write("  PoS metrics for direct comparison.\n\n")
        f.write("=" * 65 + "\n")
        f.write("KEY NUMERICAL RESULTS (Full 500-Epoch Simulation)\n")
        f.write("=" * 65 + "\n\n")

        f.write("--- Information-Geometric Metrics ---\n")
        f.write(f"  Initial FR Distance to Uniform:     {fr_dist_hist[0]:.4f}\n")
        f.write(f"  Pre-shock FR Distance (Epoch 249):  {fr_dist_hist[249]:.4f}\n")
        f.write(f"  Post-shock FR Distance (Epoch 251): {fr_dist_hist[251]:.4f}\n")
        f.write(f"  Recovery FR Distance (Epoch 400):   {fr_dist_hist[400]:.4f}\n")
        f.write(f"  Final FR Distance (Epoch 499):      {fr_dist_hist[-1]:.4f}\n\n")

        f.write("--- Traditional PoS Metrics ---\n")
        f.write(f"  Initial Gini:          {gini_hist[0]:.4f}\n")
        f.write(f"  Pre-shock Gini (249):  {gini_hist[249]:.4f}\n")
        f.write(f"  Post-shock Gini (251): {gini_hist[251]:.4f}\n")
        f.write(f"  Final Gini (499):      {gini_hist[-1]:.4f}\n\n")

        f.write(f"  Initial HHI:           {hhi_hist[0]:.4f}\n")
        f.write(f"  Pre-shock HHI (249):   {hhi_hist[249]:.4f}\n")
        f.write(f"  Post-shock HHI (251):  {hhi_hist[251]:.4f}\n")
        f.write(f"  Final HHI (499):       {hhi_hist[-1]:.4f}\n\n")

        f.write(f"  Initial Nakamoto:      {int(nakamoto_hist[0])}\n")
        f.write(f"  Pre-shock Nakamoto:    {int(nakamoto_hist[249])}\n")
        f.write(f"  Post-shock Nakamoto:   {int(nakamoto_hist[251])}\n")
        f.write(f"  Final Nakamoto:        {int(nakamoto_hist[-1])}\n\n")

        f.write(f"  Initial Shannon H:     {entropy_hist[0]:.4f}\n")
        f.write(f"  Pre-shock Shannon H:   {entropy_hist[249]:.4f}\n")
        f.write(f"  Post-shock Shannon H:  {entropy_hist[251]:.4f}\n")
        f.write(f"  Final Shannon H:       {entropy_hist[-1]:.4f}\n\n")

        f.write("--- Key Insight ---\n")
        shock_fr_delta = fr_dist_hist[251] - fr_dist_hist[249]
        shock_gini_delta = gini_hist[251] - gini_hist[249]
        shock_nakamoto_delta = nakamoto_hist[251] - nakamoto_hist[249]
        f.write(f"  FR Distance jump at shock:   {shock_fr_delta:+.4f}\n")
        f.write(f"  Gini jump at shock:          {shock_gini_delta:+.4f}\n")
        f.write(f"  Nakamoto change at shock:    {int(shock_nakamoto_delta):+d}\n")
        f.write("  -> Fisher-Rao captures the geometric magnitude of the shock\n")
        f.write("     while Nakamoto Coefficient (discrete) may show no change\n")
        f.write("     until a threshold is actually crossed.\n")

    print("  -> Saved output/simulation_results.txt")


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Information Geometry for PoS - Part 2 Simulations")
    print("=" * 60)

    print("\n[1/4] Jacobi Fields & Dynamical Stability...")
    compute_jacobi_field_evolution()

    print("\n[2/4] NGD vs SGD Governance Optimization...")
    simulate_ngd_vs_sgd()

    print("\n[3/4] Replicator Dynamics...")
    simulate_replicator_dynamics()

    print("\n[4/4] Full Network Simulation (500 epochs)...")
    run_full_network_simulation()

    print("\n" + "=" * 60)
    print("Part 2 and full simulation complete!")
    print("  Plots: output/*.png")
    print("  Data:  output/csv/*.csv")
    print("  Summary: output/simulation_results.txt")
    print("=" * 60)
