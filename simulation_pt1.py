import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import ternary
import scipy.integrate as integrate
from scipy.spatial.distance import jensenshannon, euclidean
from scipy.stats import entropy
import csv
import os

# Create output directory
os.makedirs('output', exist_ok=True)
os.makedirs('output/csv', exist_ok=True)

# ============================================================================
# Traditional PoS Metrics (for comparison baselines)
# ============================================================================

def gini_coefficient(theta):
    """Gini coefficient: 0 = perfect equality, 1 = perfect inequality."""
    n = len(theta)
    sorted_t = np.sort(theta)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_t) / (n * np.sum(sorted_t))) - (n + 1) / n

def nakamoto_coefficient(theta):
    """Minimum number of validators controlling >33% stake."""
    sorted_desc = np.sort(theta)[::-1]
    cumsum = np.cumsum(sorted_desc)
    idx = np.searchsorted(cumsum, 1.0 / 3.0, side='right')
    return int(idx + 1)

def herfindahl_index(theta):
    """HHI: sum of squared stake fractions. 1/N = perfect decentralization, 1 = monopoly."""
    return np.sum(theta ** 2)

def shannon_entropy(theta):
    """Shannon entropy of stake distribution. Higher = more decentralized."""
    eps = 1e-15
    return -np.sum(theta * np.log(theta + eps))

def max_stake_fraction(theta):
    """Largest single validator stake fraction."""
    return np.max(theta)

# ============================================================================
# Information-Geometric Metrics (from Research Paper)
# ============================================================================

def compute_fisher_metric(theta):
    """
    FIM tensor g_ij = diag(1/theta_i) for categorical distribution.
    ds^2 = sum( (d theta_i)^2 / theta_i )
    """
    eps = 1e-10
    return np.diag(1.0 / (theta + eps))

def fisher_rao_distance(theta, phi):
    """
    D_R(theta, phi) = 2 * arccos( sum( sqrt(theta_i * phi_i) ) )
    The Bhattacharyya coefficient rho = sum(sqrt(theta_i * phi_i)).
    """
    rho = np.sum(np.sqrt(theta * phi))
    rho = np.clip(rho, 0.0, 1.0)
    return 2.0 * np.arccos(rho)

def simplex_to_sphere(theta):
    """
    Coordinate transformation psi_i = 2*sqrt(theta_i)
    Maps probability simplex to positive orthant of radius-2 hypersphere.
    """
    return 2.0 * np.sqrt(theta)

# ---------------------------------------------------------------------------
# Section 1: Staking Simplex & Fisher Information Metric
# ---------------------------------------------------------------------------

def plot_fisher_metric_weights():
    """
    Visualizes the FIM weight 1/theta_i across the 3-simplex using a ternary plot.
    The term 1/theta_i is the 'local cost' of movement - it explodes near boundaries
    reflecting the high informational impact of small validators changing.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    figure, tax = ternary.figure(ax=ax, scale=100)
    tax.boundary(linewidth=2.0)
    tax.gridlines(multiple=20, color="blue")

    def fim_trace(p):
        eps = 1e-3
        p_norm = np.array(p) / sum(p)
        return np.sum(1.0 / (p_norm + eps))

    tax.heatmapf(fim_trace, boundary=True, style="t", cmap="viridis", vmax=50)
    tax.set_title(r"Trace of Fisher Information Metric $\mathrm{tr}(G) = \sum 1/\theta_i$"
                  "\nover 3-Validator Simplex (Yellow = High geometric cost near boundaries)",
                  fontsize=11, pad=20)
    tax.left_axis_label("Validator 3 Stake", fontsize=10)
    tax.right_axis_label("Validator 2 Stake", fontsize=10)
    tax.bottom_axis_label("Validator 1 Stake", fontsize=10)

    tax.clear_matplotlib_ticks()
    tax.get_axes().axis('off')
    plt.tight_layout()
    plt.savefig('output/01_fisher_metric_weights.png', dpi=300)
    plt.close()

    # CSV: sample FIM trace values along specific simplex lines
    rows = []
    for a in np.linspace(0.01, 0.98, 50):
        b = (1 - a) / 2
        theta = np.array([a, b, b])
        g = compute_fisher_metric(theta)
        rows.append({
            'theta_1': f"{a:.4f}", 'theta_2': f"{b:.4f}", 'theta_3': f"{b:.4f}",
            'FIM_trace': f"{np.trace(g):.4f}",
            'FIM_g11': f"{g[0,0]:.4f}", 'FIM_g22': f"{g[1,1]:.4f}", 'FIM_g33': f"{g[2,2]:.4f}",
            'Shannon_Entropy': f"{shannon_entropy(theta):.4f}",
            'Gini': f"{gini_coefficient(theta):.4f}",
            'HHI': f"{herfindahl_index(theta):.4f}",
        })
    with open('output/csv/01_fisher_metric_samples.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/01_fisher_metric_samples.csv")


def simulate_whale_vs_sybil():
    """
    Demonstrates the key insight of Section 2.2: Euclidean distance treats boundary and
    interior changes identically, but Fisher-Rao distance correctly penalizes
    changes near the boundary (small validators exiting) far more heavily.

    Paper scenarios:
      - Whale Shift: 50% -> 49% (Delta = -0.01)
      - Sybil Death: 1% -> ~0% (Delta = -0.01)  [topological change: node removal]
    """
    # Whale Shift: dominant validator loses 1%
    theta_whale_start = np.array([0.50, 0.25, 0.25])
    theta_whale_end   = np.array([0.49, 0.255, 0.255])

    # Sybil Death: marginal validator drops to near-zero (paper: 1% -> 0%)
    theta_sybil_start = np.array([0.01, 0.495, 0.495])
    theta_sybil_end   = np.array([0.0001, 0.49995, 0.49995])

    # Compute distances
    dist_euc_whale = np.linalg.norm(theta_whale_start - theta_whale_end)
    dist_euc_sybil = np.linalg.norm(theta_sybil_start - theta_sybil_end)

    dist_fr_whale = fisher_rao_distance(theta_whale_start, theta_whale_end)
    dist_fr_sybil = fisher_rao_distance(theta_sybil_start, theta_sybil_end)

    # KL Divergence both directions
    kl_whale_fwd = entropy(theta_whale_start, theta_whale_end)
    kl_sybil_fwd = entropy(theta_sybil_start, theta_sybil_end)

    # Jensen-Shannon (symmetric)
    js_whale = jensenshannon(theta_whale_start, theta_whale_end)
    js_sybil = jensenshannon(theta_sybil_start, theta_sybil_end)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Bar comparison
    ax = axes[0]
    x = np.arange(2)
    width = 0.2
    euc_vals = [dist_euc_whale, dist_euc_sybil]
    fr_vals  = [dist_fr_whale, dist_fr_sybil]
    kl_vals  = [kl_whale_fwd, kl_sybil_fwd]
    js_vals  = [js_whale, js_sybil]

    bars1 = ax.bar(x - 1.5*width, euc_vals, width, label='Euclidean', color='#4ECDC4')
    bars2 = ax.bar(x - 0.5*width, fr_vals, width, label='Fisher-Rao', color='#FF6B6B')
    bars3 = ax.bar(x + 0.5*width, kl_vals, width, label='KL Divergence', color='#45B7D1')
    bars4 = ax.bar(x + 1.5*width, js_vals, width, label='Jensen-Shannon', color='#96CEB4')

    ax.set_ylabel('Distance Measure', fontsize=12)
    ax.set_title('Whale Shift vs Sybil Death:\nAll Distance Metrics Compared', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(['Whale (50%→49%)', 'Sybil (1%→~0%)'])
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    # Annotate Fisher-Rao ratio
    ratio = dist_fr_sybil / dist_fr_whale if dist_fr_whale > 0 else float('inf')
    ax.annotate(f'Fisher-Rao ratio:\nSybil/Whale = {ratio:.1f}x',
                xy=(1, fr_vals[1]), xytext=(0.5, fr_vals[1] * 1.3),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10, color='red', fontweight='bold')

    # Right: FIM weight visualization along boundary approach
    ax2 = axes[1]
    theta_range = np.linspace(0.001, 0.5, 200)
    fim_weight = 1.0 / theta_range
    ax2.plot(theta_range, fim_weight, 'r-', lw=2.5, label=r'FIM weight $1/\theta_i$')
    ax2.axvline(x=0.01, color='blue', linestyle='--', alpha=0.7, label='Sybil validator (1%)')
    ax2.axvline(x=0.50, color='green', linestyle='--', alpha=0.7, label='Whale validator (50%)')
    ax2.fill_between(theta_range[theta_range < 0.05], fim_weight[theta_range < 0.05],
                     alpha=0.2, color='red', label='Danger zone (high cost)')
    ax2.set_xlabel(r'Stake fraction $\theta_i$', fontsize=12)
    ax2.set_ylabel(r'Geometric weight $1/\theta_i$', fontsize=12)
    ax2.set_title(r'FIM Weight: Why $\theta_i \to 0$ is Catastrophic', fontsize=13)
    ax2.set_ylim(0, 150)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('output/02_whale_vs_sybil.png', dpi=300)
    plt.close()

    # CSV: detailed comparison table
    rows = [
        {
            'Scenario': 'Whale Shift (50% -> 49%)',
            'Start_Distribution': str(theta_whale_start.tolist()),
            'End_Distribution': str(theta_whale_end.tolist()),
            'Euclidean_Distance': f"{dist_euc_whale:.6f}",
            'Fisher_Rao_Distance': f"{dist_fr_whale:.6f}",
            'KL_Divergence': f"{kl_whale_fwd:.6f}",
            'Jensen_Shannon': f"{js_whale:.6f}",
            'Start_Gini': f"{gini_coefficient(theta_whale_start):.4f}",
            'End_Gini': f"{gini_coefficient(theta_whale_end):.4f}",
            'Start_HHI': f"{herfindahl_index(theta_whale_start):.4f}",
            'End_HHI': f"{herfindahl_index(theta_whale_end):.4f}",
            'Start_Shannon_Entropy': f"{shannon_entropy(theta_whale_start):.4f}",
            'End_Shannon_Entropy': f"{shannon_entropy(theta_whale_end):.4f}",
        },
        {
            'Scenario': 'Sybil Death (1% -> ~0%)',
            'Start_Distribution': str(theta_sybil_start.tolist()),
            'End_Distribution': str(theta_sybil_end.tolist()),
            'Euclidean_Distance': f"{dist_euc_sybil:.6f}",
            'Fisher_Rao_Distance': f"{dist_fr_sybil:.6f}",
            'KL_Divergence': f"{kl_sybil_fwd:.6f}",
            'Jensen_Shannon': f"{js_sybil:.6f}",
            'Start_Gini': f"{gini_coefficient(theta_sybil_start):.4f}",
            'End_Gini': f"{gini_coefficient(theta_sybil_end):.4f}",
            'Start_HHI': f"{herfindahl_index(theta_sybil_start):.4f}",
            'End_HHI': f"{herfindahl_index(theta_sybil_end):.4f}",
            'Start_Shannon_Entropy': f"{shannon_entropy(theta_sybil_start):.4f}",
            'End_Shannon_Entropy': f"{shannon_entropy(theta_sybil_end):.4f}",
        },
    ]
    with open('output/csv/02_whale_vs_sybil.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/02_whale_vs_sybil.csv")


# ---------------------------------------------------------------------------
# Section 2: Spherical Isometry
# ---------------------------------------------------------------------------

def plot_spherical_isometry():
    """
    Maps the 3-validator simplex to the positive orthant of the radius-2 hypersphere
    via psi_i = 2*sqrt(theta_i), proving the Fisher metric becomes Euclidean on the
    sphere. Includes a network evolution trajectory drifting toward centralization.
    """
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Positive orthant of radius-2 sphere
    u = np.linspace(0, np.pi/2, 50)
    v = np.linspace(0, np.pi/2, 50)
    x = 2 * np.outer(np.cos(u), np.sin(v))
    y = 2 * np.outer(np.sin(u), np.sin(v))
    z = 2 * np.outer(np.ones(np.size(u)), np.cos(v))

    ax.plot_surface(x, y, z, color='cyan', alpha=0.2, edgecolor='none')

    # Random simplex points mapped to sphere
    np.random.seed(42)
    n_points = 100
    simplex_points = np.random.dirichlet([1, 1, 1], n_points)
    sphere_points = simplex_to_sphere(simplex_points)

    # Network evolution trajectory (drift toward centralization at vertex 0)
    trajectory = np.zeros((50, 3))
    trajectory[0] = [0.333, 0.333, 0.334]
    for i in range(1, 50):
        drift = np.array([0.02, -0.01, -0.01])
        noise = np.random.normal(0, 0.005, 3)
        next_step = trajectory[i-1] + drift + noise
        next_step = np.clip(next_step, 0.001, 0.99)
        trajectory[i] = next_step / np.sum(next_step)

    sphere_traj = simplex_to_sphere(trajectory)

    ax.scatter(sphere_points[:,0], sphere_points[:,1], sphere_points[:,2],
               c='blue', s=10, alpha=0.5, label='Random States')
    ax.plot(sphere_traj[:,0], sphere_traj[:,1], sphere_traj[:,2],
            c='red', lw=2.5, marker='o', markersize=3, label='Centralization Trajectory')

    # Mark key points
    center = simplex_to_sphere(np.array([1/3, 1/3, 1/3]))
    ax.scatter(*center, c='gold', marker='*', s=300, zorder=10, edgecolors='k',
               label=r'Max Entropy (Uniform $\theta_i=1/3$)')

    # Mark vertices (total centralization)
    for i, (vx, vy, vz, name) in enumerate([
        (2,0,0,'V1 Monopoly'), (0,2,0,'V2 Monopoly'), (0,0,2,'V3 Monopoly')]):
        ax.scatter(vx, vy, vz, c='red', marker='X', s=100, zorder=10)
        ax.text(vx, vy, vz + 0.1, name, fontsize=8, ha='center')

    ax.set_xlim([0, 2.2])
    ax.set_ylim([0, 2.2])
    ax.set_zlim([0, 2.2])
    ax.set_xlabel(r'$\psi_1 = 2\sqrt{\theta_1}$', fontsize=11)
    ax.set_ylabel(r'$\psi_2 = 2\sqrt{\theta_2}$', fontsize=11)
    ax.set_zlabel(r'$\psi_3 = 2\sqrt{\theta_3}$', fontsize=11)
    ax.set_title(r'Staking Simplex $\to$ Positive Orthant of $S^2(r=2)$'
                 '\nFisher metric becomes standard Euclidean on the sphere',
                 fontsize=12)
    ax.view_init(elev=25, azim=40)
    ax.legend(loc='upper left', fontsize=9)

    plt.tight_layout()
    plt.savefig('output/03_spherical_isometry_3d.png', dpi=300)
    plt.close()

    # CSV: trajectory on the simplex + sphere with metrics at each step
    uniform = np.array([1/3, 1/3, 1/3])
    rows = []
    for i in range(len(trajectory)):
        t = trajectory[i]
        s = sphere_traj[i]
        rows.append({
            'Step': i,
            'theta_1': f"{t[0]:.4f}", 'theta_2': f"{t[1]:.4f}", 'theta_3': f"{t[2]:.4f}",
            'psi_1': f"{s[0]:.4f}", 'psi_2': f"{s[1]:.4f}", 'psi_3': f"{s[2]:.4f}",
            'FR_Distance_to_Uniform': f"{fisher_rao_distance(t, uniform):.4f}",
            'Euclidean_Distance_to_Uniform': f"{np.linalg.norm(t - uniform):.4f}",
            'Shannon_Entropy': f"{shannon_entropy(t):.4f}",
            'Gini': f"{gini_coefficient(t):.4f}",
            'HHI': f"{herfindahl_index(t):.4f}",
            'Nakamoto_Coefficient': nakamoto_coefficient(t),
            'Max_Stake': f"{max_stake_fraction(t):.4f}",
        })
    with open('output/csv/03_spherical_trajectory.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/03_spherical_trajectory.csv")


# ---------------------------------------------------------------------------
# Section 3: Fisher-Rao Distance & Centralization Metric
# ---------------------------------------------------------------------------

def compute_mrisk_heatmap():
    """
    Computes M_risk as defined in Section 4.2:
      M_risk = min_{phi in C_threshold} D_R(theta_t, phi)

    NOTE: For N=3 validators, the 33% threshold is trivially satisfied everywhere
    (by pigeonhole, at least one validator always has >= 1/3 stake). So we use
    meaningful BFT thresholds for the 3-validator visualization:
      - Left:  C_50% - majority control (one validator can dominate block production)
      - Right: C_67% - supermajority (one validator can finalize alone in BFT)

    For N >> 3, the paper's C_33% threshold would produce a non-trivial heatmap.
    """
    def mrisk_threshold(p, threshold):
        """Fisher-Rao distance to the nearest point where any validator exceeds threshold."""
        s = sum(p)
        if s == 0:
            return 0
        p_norm = np.array(p) / s
        # If already in the unsafe region, distance is 0
        if np.max(p_norm) >= threshold:
            return 0.0
        # For each validator, find closest boundary point where that validator = threshold
        dists = []
        for i in range(3):
            phi = p_norm.copy()
            phi[i] = threshold
            others = [j for j in range(3) if j != i]
            remainder = 1.0 - threshold
            other_sum = sum(phi[j] for j in others)
            if other_sum > 0:
                for j in others:
                    phi[j] = remainder * (phi[j] / other_sum)
            else:
                for j in others:
                    phi[j] = remainder / len(others)
            phi = np.clip(phi, 1e-10, None)
            phi /= np.sum(phi)
            dists.append(fisher_rao_distance(p_norm, phi))
        return min(dists) if dists else 0

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Left: Distance to C_50% (majority control)
    ax1 = axes[0]
    figure1, tax1 = ternary.figure(ax=ax1, scale=100)
    tax1.boundary(linewidth=2.0)
    tax1.heatmapf(lambda p: mrisk_threshold(p, 0.50), boundary=True, style="t", cmap="magma")
    tax1.set_title(r"$M_{risk}$ to $C_{50\%}$ (Majority Control)"
                   "\nFR distance to any validator having >50%",
                   fontsize=10, pad=20)
    tax1.left_axis_label("V3", fontsize=9)
    tax1.right_axis_label("V2", fontsize=9)
    tax1.bottom_axis_label("V1", fontsize=9)
    tax1.clear_matplotlib_ticks()
    tax1.get_axes().axis('off')

    # Center: Distance to C_67% (supermajority / BFT finality)
    ax2 = axes[1]
    figure2, tax2 = ternary.figure(ax=ax2, scale=100)
    tax2.boundary(linewidth=2.0)
    tax2.heatmapf(lambda p: mrisk_threshold(p, 0.67), boundary=True, style="t", cmap="magma")
    tax2.set_title(r"$M_{risk}$ to $C_{67\%}$ (BFT Supermajority)"
                   "\nFR distance to any validator having >67%",
                   fontsize=10, pad=20)
    tax2.left_axis_label("V3", fontsize=9)
    tax2.right_axis_label("V2", fontsize=9)
    tax2.bottom_axis_label("V1", fontsize=9)
    tax2.clear_matplotlib_ticks()
    tax2.get_axes().axis('off')

    # Right: Distance to edge singularity (validator exit / topological change)
    ax3 = axes[2]
    figure3, tax3 = ternary.figure(ax=ax3, scale=100)
    tax3.boundary(linewidth=2.0)

    def mrisk_edge(p):
        """Distance to nearest edge singularity (validator drops to 0)."""
        s = sum(p)
        if s == 0:
            return 0
        p_norm = np.array(p) / s
        dists = []
        for i in range(3):
            target = p_norm.copy()
            target[i] = 1e-10
            remaining = [j for j in range(3) if j != i]
            r_sum = sum(target[j] for j in remaining)
            if r_sum > 0:
                for j in remaining:
                    target[j] = target[j] / r_sum * (1.0 - 1e-10)
            target = np.clip(target, 1e-10, None)
            target /= np.sum(target)
            dists.append(fisher_rao_distance(p_norm, target))
        return min(dists) if dists else 0

    tax3.heatmapf(mrisk_edge, boundary=True, style="t", cmap="magma")
    tax3.set_title("Distance to Edge Singularity\n"
                   "(Validator Exit / Topological Change)",
                   fontsize=10, pad=20)
    tax3.left_axis_label("V3", fontsize=9)
    tax3.right_axis_label("V2", fontsize=9)
    tax3.bottom_axis_label("V1", fontsize=9)
    tax3.clear_matplotlib_ticks()
    tax3.get_axes().axis('off')

    plt.suptitle(r"Geodesic Distance to Singularity $M_{risk}$"
                 "\nNote: For N=3, C_33% is trivially satisfied everywhere; "
                 "shown here for C_50%, C_67%, and edge singularity",
                 fontsize=12, y=1.04)
    plt.tight_layout()
    plt.savefig('output/06_mrisk_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

    # CSV: M_risk values along key simplex lines for all thresholds
    rows = []
    for a in np.linspace(0.01, 0.98, 80):
        b = (1 - a) / 2
        theta = np.array([a, b, b])
        uniform = np.array([1/3, 1/3, 1/3])
        rows.append({
            'theta_1': f"{a:.4f}", 'theta_2': f"{b:.4f}", 'theta_3': f"{b:.4f}",
            'M_risk_C50': f"{mrisk_threshold((a*100, b*100, b*100), 0.50):.4f}",
            'M_risk_C67': f"{mrisk_threshold((a*100, b*100, b*100), 0.67):.4f}",
            'M_risk_Edge': f"{mrisk_edge((a*100, b*100, b*100)):.4f}",
            'FR_Distance_to_Uniform': f"{fisher_rao_distance(theta, uniform):.4f}",
            'Euclidean_to_Uniform': f"{np.linalg.norm(theta - uniform):.4f}",
            'Nakamoto_Coefficient': nakamoto_coefficient(theta),
            'Shannon_Entropy': f"{shannon_entropy(theta):.4f}",
            'Gini': f"{gini_coefficient(theta):.4f}",
            'HHI': f"{herfindahl_index(theta):.4f}",
            'Max_Stake': f"{max_stake_fraction(theta):.4f}",
        })
    with open('output/csv/06_mrisk_comparison.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/06_mrisk_comparison.csv")


def compare_metrics():
    """
    Compares Euclidean, KL, Wasserstein-proxy, and Fisher-Rao distances (Section 4.3, Table 1)
    between a uniform distribution and a gradually centralizing distribution.
    Also tracks traditional PoS metrics for side-by-side comparison.
    """
    N = 10
    uniform = np.ones(N) / N

    alpha_vals = np.linspace(0, 0.99, 100)
    d_euc, d_kl, d_fr, d_wass = [], [], [], []
    trad_gini, trad_hhi, trad_entropy, trad_nakamoto = [], [], [], []

    for alpha in alpha_vals:
        centralized = np.zeros(N)
        centralized[0] = 1.0
        target = (1 - alpha) * uniform + alpha * centralized
        # Ensure valid distribution
        target = np.clip(target, 1e-12, None)
        target /= np.sum(target)

        d_euc.append(euclidean(uniform, target))

        target_kl = target + 1e-15
        target_kl /= np.sum(target_kl)
        d_kl.append(entropy(uniform, target_kl))

        d_fr.append(fisher_rao_distance(uniform, target))

        d_wass.append(np.sum(np.abs(np.cumsum(uniform) - np.cumsum(target))))

        trad_gini.append(gini_coefficient(target))
        trad_hhi.append(herfindahl_index(target))
        trad_entropy.append(shannon_entropy(target))
        trad_nakamoto.append(nakamoto_coefficient(target))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Top-left: Information-geometric distances
    ax = axes[0, 0]
    ax.plot(alpha_vals, d_fr, label='Fisher-Rao', lw=2.5, color='#FF6B6B')
    ax.plot(alpha_vals, d_euc, label='Euclidean', lw=2, color='#4ECDC4')
    ax.plot(alpha_vals, d_wass, label='Wasserstein-proxy', lw=2, linestyle='--', color='#45B7D1')
    ax.plot(alpha_vals, np.clip(d_kl, 0, 5), label='KL Divergence (clipped)', lw=2, color='#96CEB4')
    ax.set_xlabel(r'Centralization Coefficient $\alpha$')
    ax.set_ylabel('Distance from Uniform')
    ax.set_title('Information-Geometric Distances')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Top-right: Traditional PoS metrics
    ax = axes[0, 1]
    ax.plot(alpha_vals, trad_gini, label='Gini Coefficient', lw=2, color='#E74C3C')
    ax.plot(alpha_vals, trad_hhi, label='HHI', lw=2, color='#3498DB')
    ax.set_xlabel(r'Centralization Coefficient $\alpha$')
    ax.set_ylabel('Metric Value')
    ax.set_title('Traditional PoS Metrics')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Bottom-left: Shannon Entropy
    ax = axes[1, 0]
    ax.plot(alpha_vals, trad_entropy, label='Shannon Entropy', lw=2.5, color='#9B59B6')
    ax.set_xlabel(r'Centralization Coefficient $\alpha$')
    ax.set_ylabel('Entropy (bits)')
    ax.set_title('Shannon Entropy (Traditional) vs Centralization')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Bottom-right: Nakamoto Coefficient
    ax = axes[1, 1]
    ax.step(alpha_vals, trad_nakamoto, label='Nakamoto Coefficient', lw=2.5, color='#F39C12', where='mid')
    ax.set_xlabel(r'Centralization Coefficient $\alpha$')
    ax.set_ylabel('Nakamoto Coefficient')
    ax.set_title('Nakamoto Coefficient (Discrete, Lagging)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    plt.suptitle('Metric Comparison Dashboard: Info-Geometric vs Traditional PoS Metrics\n'
                 'as Network Centralizes from Uniform to Single-Validator Monopoly (N=10)',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig('output/05_fisher_rao_vs_euclidean.png', dpi=300, bbox_inches='tight')
    plt.savefig('output/12_metric_comparison_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()

    # CSV: full comparison table
    rows = []
    for i, alpha in enumerate(alpha_vals):
        rows.append({
            'Centralization_Alpha': f"{alpha:.4f}",
            'Euclidean_Distance': f"{d_euc[i]:.6f}",
            'Fisher_Rao_Distance': f"{d_fr[i]:.6f}",
            'KL_Divergence': f"{d_kl[i]:.6f}",
            'Wasserstein_Proxy': f"{d_wass[i]:.6f}",
            'Gini_Coefficient': f"{trad_gini[i]:.4f}",
            'HHI': f"{trad_hhi[i]:.4f}",
            'Shannon_Entropy': f"{trad_entropy[i]:.4f}",
            'Nakamoto_Coefficient': trad_nakamoto[i],
        })
    with open('output/csv/05_metric_comparison.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/05_metric_comparison.csv")


# ---------------------------------------------------------------------------
# Section 4: Scalar Curvature & Phase Transitions
# ---------------------------------------------------------------------------

def simulate_phase_transition():
    """
    Simulates the Ruppeiner geometry prediction from Section 5.2:
    Scalar curvature R diverges at phase transitions (R -> +/- inf at critical point).

    Models a 'bank run' where validator behavior correlation increases,
    the Herfindahl index (curvature proxy) spikes, and the network undergoes
    a liveness failure when correlation length becomes infinite.

    Uses a proper curvature proxy: for the categorical distribution on the
    (N-1)-simplex, scalar curvature R = N(N-2)/4 is constant. But for
    interacting validators (correlated behavior), the effective curvature
    diverges. We model this via the inverse participation ratio.
    """
    epochs = 200
    N = 20

    # State variables
    stake = np.ones(N) / N  # Start uniform
    correlation = np.zeros(epochs)
    curvature_proxy = np.zeros(epochs)
    hhi_hist = np.zeros(epochs)
    entropy_hist = np.zeros(epochs)
    gini_hist = np.zeros(epochs)
    nakamoto_hist = np.zeros(epochs)
    fr_dist_hist = np.zeros(epochs)
    safety_metric = np.zeros(epochs)

    uniform = np.ones(N) / N
    T_c = 150  # Phase transition epoch

    np.random.seed(99)
    stake_raw = np.ones(N)

    for t in range(epochs):
        theta = stake_raw / np.sum(stake_raw)

        # Correlation increases toward critical point
        if t < T_c:
            # Power-law divergence: correlation ~ (T_c - t)^(-0.5)
            tau = (T_c - t) / T_c
            corr = 1.0 - tau ** 0.5
            # Rich-get-richer with increasing correlation
            rewards = theta * (1.0 + 0.1 * corr * theta)
            noise_scale = 0.01 * (1.0 - corr)
            noise = np.random.normal(0, noise_scale, N)
            stake_raw = stake_raw + rewards + noise
            # Top validators get correlated boost (herd behavior)
            top_3 = np.argsort(theta)[-3:]
            stake_raw[top_3] *= (1.0 + 0.005 * corr)
        else:
            # Post-failure: rapid collapse to concentrated state
            corr = 0.99
            decay = np.exp(-(t - T_c) / 10)
            top_2 = np.argsort(theta)[-2:]
            stake_raw[top_2] *= 1.02
            # Small validators exit
            small = theta < np.median(theta)
            stake_raw[small] *= (0.95 + 0.05 * decay)

        stake_raw = np.clip(stake_raw, 1e-6, None)
        theta = stake_raw / np.sum(stake_raw)

        # Record metrics
        correlation[t] = corr
        # Curvature proxy: inverse of (1 - max_correlation) ~ diverges at transition
        curvature_proxy[t] = 1.0 / (1.0 - corr + 1e-4)
        hhi_hist[t] = herfindahl_index(theta)
        entropy_hist[t] = shannon_entropy(theta)
        gini_hist[t] = gini_coefficient(theta)
        nakamoto_hist[t] = nakamoto_coefficient(theta)
        fr_dist_hist[t] = fisher_rao_distance(theta, uniform)
        safety_metric[t] = 1.0 - corr

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    # Top-left: Scalar Curvature Proxy (THE key plot from Section 5)
    ax = axes[0, 0]
    ax.plot(range(epochs), curvature_proxy, color='red', lw=2.5, label='Scalar Curvature Proxy R')
    ax.axvline(x=T_c, color='k', linestyle='--', lw=2, label=f'Phase Transition (t={T_c})')
    ax.set_ylabel(r'Curvature Proxy $R$', fontsize=11)
    ax.set_title(r'Scalar Curvature Divergence $R \to \infty$ at Phase Transition', fontsize=11)
    ax.set_yscale('log')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Top-right: Fisher-Rao distance to uniform
    ax = axes[0, 1]
    ax.plot(range(epochs), fr_dist_hist, color='purple', lw=2.5, label='Fisher-Rao Distance')
    ax.axvline(x=T_c, color='k', linestyle='--', lw=1)
    ax.set_ylabel('FR Distance to Uniform')
    ax.set_title('Fisher-Rao Centralization Metric', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Mid-left: HHI
    ax = axes[1, 0]
    ax.plot(range(epochs), hhi_hist, color='orange', lw=2, label='HHI (Traditional)')
    ax.axvline(x=T_c, color='k', linestyle='--', lw=1)
    ax.axhline(y=1/N, color='green', linestyle=':', alpha=0.5, label=f'Perfect decentralization (1/{N})')
    ax.set_ylabel('HHI')
    ax.set_title('Herfindahl-Hirschman Index (Traditional)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Mid-right: Nakamoto Coefficient
    ax = axes[1, 1]
    ax.step(range(epochs), nakamoto_hist, color='#F39C12', lw=2, label='Nakamoto Coefficient', where='mid')
    ax.axvline(x=T_c, color='k', linestyle='--', lw=1)
    ax.set_ylabel('Nakamoto Coefficient')
    ax.set_title('Nakamoto Coefficient (Discrete/Lagging)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Bottom-left: Shannon Entropy
    ax = axes[2, 0]
    ax.plot(range(epochs), entropy_hist, color='#9B59B6', lw=2, label='Shannon Entropy')
    ax.axvline(x=T_c, color='k', linestyle='--', lw=1)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Entropy')
    ax.set_title('Shannon Entropy (Traditional)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Bottom-right: Gini
    ax = axes[2, 1]
    ax.plot(range(epochs), gini_hist, color='#E74C3C', lw=2, label='Gini Coefficient')
    ax.axvline(x=T_c, color='k', linestyle='--', lw=1)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Gini')
    ax.set_title('Gini Coefficient (Traditional)', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Phase Transition Detection: Information-Geometric vs Traditional Metrics\n'
                 'Bank Run Scenario with Liveness Failure at Epoch 150',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig('output/08_phase_transition.png', dpi=300, bbox_inches='tight')
    plt.savefig('output/07_curvature_thermometer.png', dpi=300, bbox_inches='tight')
    plt.close()

    # CSV: epoch-by-epoch readings for all metrics
    rows = []
    for t in range(epochs):
        rows.append({
            'Epoch': t,
            'Correlation': f"{correlation[t]:.6f}",
            'Curvature_Proxy_R': f"{curvature_proxy[t]:.4f}",
            'Fisher_Rao_Distance': f"{fr_dist_hist[t]:.6f}",
            'Safety_Metric': f"{safety_metric[t]:.6f}",
            'HHI': f"{hhi_hist[t]:.6f}",
            'Shannon_Entropy': f"{entropy_hist[t]:.4f}",
            'Gini_Coefficient': f"{gini_hist[t]:.4f}",
            'Nakamoto_Coefficient': int(nakamoto_hist[t]),
            'Phase': 'Pre-Transition' if t < T_c else 'Post-Failure',
        })
    with open('output/csv/08_phase_transition.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("  -> Saved output/csv/08_phase_transition.csv")


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Information Geometry for PoS - Part 1 Simulations")
    print("=" * 60)

    print("\n[1/5] Fisher Information Metric Weights...")
    plot_fisher_metric_weights()

    print("\n[2/5] Whale Shift vs Sybil Death...")
    simulate_whale_vs_sybil()

    print("\n[3/5] Spherical Isometry Mapping...")
    plot_spherical_isometry()

    print("\n[4/5] M_risk Heatmap - Geodesic Distance to C_33%...")
    compute_mrisk_heatmap()

    print("\n[5/5] Metric Comparison Dashboard + Phase Transition...")
    compare_metrics()
    simulate_phase_transition()

    print("\n" + "=" * 60)
    print("Part 1 complete. Outputs:")
    print("  Plots: output/*.png")
    print("  Data:  output/csv/*.csv")
    print("=" * 60)
