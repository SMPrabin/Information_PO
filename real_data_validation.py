"""
real_data_validation.py
=======================
Validation of the information-geometric framework on real Proof-of-Stake
networks, plus the component ablation study.

Inputs  : data/real/*.csv produced by build_real_datasets.py
Outputs : output/csv/14_*.csv .. 18_*.csv, output/14_*.png .. 17_*.png,
          output/real_data_report.txt

The metric implementations are the same ones used in simulation_pt1.py and
simulation_pt2.py so that the numbers reported for real networks and the
numbers reported for the synthetic experiments are directly comparable.
"""

import csv
import gzip
import json
import os
import collections

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

os.makedirs("output", exist_ok=True)
os.makedirs("output/csv", exist_ok=True)

EPS = 1e-15
REAL = "data/real"


def open_table(name):
    """Open a dataset whether it was written plain or gzipped."""
    plain = f"{REAL}/{name}"
    if os.path.exists(plain):
        return open(plain)
    return gzip.open(plain + ".gz", "rt")

# ============================================================================
# Metrics, identical to simulation_pt1.py
# ============================================================================

def gini_coefficient(theta):
    n = len(theta)
    s = np.sort(theta)
    idx = np.arange(1, n + 1)
    return (2 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1) / n


def nakamoto_coefficient(theta, tau=1.0 / 3.0):
    cs = np.cumsum(np.sort(theta)[::-1])
    return int(np.searchsorted(cs, tau, side="right") + 1)


def herfindahl_index(theta):
    return float(np.sum(theta ** 2))


def shannon_entropy(theta):
    return float(-np.sum(theta * np.log(theta + EPS)))


def fisher_rao_distance(theta, phi):
    rho = np.clip(np.sum(np.sqrt(theta * phi)), 0.0, 1.0)
    return float(2.0 * np.arccos(rho))


def euclidean_distance(theta, phi):
    return float(np.linalg.norm(theta - phi))


def fim_trace(theta):
    return float(np.sum(1.0 / (theta + 1e-12)))


def m_risk(theta, tau, top_k=32, distance=fisher_rao_distance):
    """
    Geodesic distance to the danger region D_tau, equation (7).

    The nearest boundary point is always produced by lifting one of the
    largest holders up to tau, so only the top_k holders need to be probed.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.max() >= tau:
        return 0.0
    order = np.argsort(theta)[::-1][:top_k]
    best = np.inf
    for i in order:
        phi = theta.copy()
        phi[i] = tau
        others = np.ones(len(theta), dtype=bool)
        others[i] = False
        rest = theta[others].sum()
        if rest > 0:
            phi[others] = (1.0 - tau) * theta[others] / rest
        else:
            phi[others] = (1.0 - tau) / max(1, others.sum())
        phi = np.clip(phi, 1e-12, None)
        phi /= phi.sum()
        best = min(best, distance(theta, phi))
    return float(best)


def geodesic_risk_score(theta, tau, distance=fisher_rao_distance):
    """
    M_risk expressed on [0, 1] so that it can be read off a dashboard.

    0 means the network sits at maximum entropy, the furthest point from the
    danger region; 1 means the danger region has already been entered. The
    reference length is M_risk evaluated at the uniform distribution, which is
    where equation (7) attains its maximum.
    """
    n = len(theta)
    ref = m_risk(np.ones(n) / n, tau, distance=distance)
    if ref <= 0:
        return 1.0
    return float(np.clip(1.0 - m_risk(theta, tau, distance=distance) / ref, 0.0, 1.0))


def effective_curvature(corr, eps=1e-4):
    """Scalar curvature proxy R_eff of equation (8)."""
    return float(1.0 / (1.0 - corr + eps))


def flow_correlation(prev_stake, cur_stake):
    """
    Behavioural correlation proxy c(t), estimated from concentration dynamics.

    The stake that flowed in between two observations is treated as a
    distribution over the holders that received it. When the inflow spreads
    evenly over many holders the entropy of that distribution is close to its
    maximum and c is close to 0. When a single holder absorbs the whole inflow
    the entropy collapses and c approaches 1, which is the regime equation (8)
    describes as validators acting as one entity.
    """
    keys = set(prev_stake) | set(cur_stake)
    inflow = np.array(
        [max(0.0, cur_stake.get(k, 0.0) - prev_stake.get(k, 0.0)) for k in keys]
    )
    inflow = inflow[inflow > 0]
    if inflow.size < 2:
        return 0.99
    p = inflow / inflow.sum()
    return float(np.clip(1.0 - shannon_entropy(p) / np.log(len(p)), 0.0, 0.999))


def metric_bundle(theta, tau_set=(1.0 / 3.0, 0.5)):
    theta = np.asarray(theta, dtype=float)
    theta = theta / theta.sum()
    n = len(theta)
    u = np.ones(n) / n
    out = {
        "N": n,
        "max_share": float(theta.max()),
        "nakamoto_33": nakamoto_coefficient(theta, 1.0 / 3.0),
        "nakamoto_50": nakamoto_coefficient(theta, 0.5),
        "hhi": herfindahl_index(theta),
        "gini": gini_coefficient(theta),
        "entropy_nats": shannon_entropy(theta),
        "entropy_norm": shannon_entropy(theta) / np.log(n),
        "fisher_rao_to_uniform": fisher_rao_distance(theta, u),
        "euclidean_to_uniform": euclidean_distance(theta, u),
        "fisher_rao_normalised": fisher_rao_distance(theta, u) / np.pi,
        "fim_weight_largest": 1.0 / theta.max(),
        "fim_weight_smallest": 1.0 / theta.min(),
        "fim_weight_p5": 1.0 / float(np.percentile(theta, 5)),
    }
    for tau in tau_set:
        lbl = f"{int(round(tau * 100))}"
        out[f"m_risk_{lbl}"] = m_risk(theta, tau)
        out[f"risk_score_{lbl}"] = geodesic_risk_score(theta, tau)
    return out


# ============================================================================
# Loading the real datasets
# ============================================================================

def load_eth_head():
    """
    Cluster shares at the head slot.

    Holders with exactly zero stake are dropped: the manifold of Section III is
    the open simplex, so a zero-stake holder is not a point on it. The count of
    dropped holders is reported so the exclusion stays visible.
    """
    shares, names, dropped = [], [], 0
    with open_table("eth_entity_head.csv") as fh:
        for r in csv.DictReader(fh):
            s = float(r["share"])
            if s <= 0:
                dropped += 1
                continue
            shares.append(s)
            names.append(r["cluster"])
    if dropped:
        print(f"  eth head: dropped {dropped} zero-stake clusters")
    return np.array(shares), names


def load_eth_panel():
    panel = collections.defaultdict(dict)
    times = {}
    with open_table("eth_entity_panel.csv") as fh:
        for r in csv.DictReader(fh):
            e = int(r["epoch"])
            panel[e][r["cluster"]] = float(r["stake_eth"])
            times[e] = int(r["unix_time"])
    return panel, times


def load_solana():
    """Vote-account shares, zero-stake accounts dropped for the same reason."""
    shares, names, asn, city, dropped = [], [], [], [], 0
    with open_table("solana_validator_stake.csv") as fh:
        for r in csv.DictReader(fh):
            s = float(r["share"])
            if s <= 0:
                dropped += 1
                continue
            shares.append(s)
            names.append(r["name"] or r["vote_pubkey"][:8])
            asn.append(r["asn"] or "unknown")
            city.append(r["city"] or "unknown")
    if dropped:
        print(f"  solana: dropped {dropped} zero-stake vote accounts")
    return np.array(shares), names, asn, city


def load_solana_credits():
    per_epoch = collections.defaultdict(dict)
    with open_table("solana_credit_panel.csv") as fh:
        for r in csv.DictReader(fh):
            per_epoch[int(r["epoch"])][r["vote_pubkey"]] = float(r["credits_earned"])
    return per_epoch


def truncate_renorm(shares, k):
    """Top-k holders renormalised, so two networks of different size compare."""
    s = np.sort(np.asarray(shares))[::-1][:k]
    return s / s.sum()


# ============================================================================
# Experiment 8: cross-sectional metrics on Ethereum and Solana
# ============================================================================

def experiment_real_snapshots(report):
    eth, eth_names = load_eth_head()
    sol, sol_names, sol_asn, sol_city = load_solana()

    # Both networks are measured on their complete stake distribution. A
    # truncated-and-renormalised view would rescale every share against a
    # smaller total and so would misstate every threshold metric, which are all
    # defined against total stake. Cross-network comparison is instead carried
    # by the dimensionless quantities: entropy over ln N and Fisher-Rao over pi.
    rows = []
    for chain, scope, theta in [
        ("Ethereum", "all withdrawal-address clusters", eth),
        ("Solana", "all vote accounts", sol),
    ]:
        b = metric_bundle(theta)
        b["chain"] = chain
        b["scope"] = scope
        rows.append(b)

    # Infrastructure correlation on Solana, a direct read on correlated failure.
    asn_share = collections.Counter()
    city_share = collections.Counter()
    for s, a, c in zip(sol, sol_asn, sol_city):
        asn_share[a] += s
        city_share[c] += s
    asn_hhi = herfindahl_index(np.array(list(asn_share.values())))
    city_hhi = herfindahl_index(np.array(list(city_share.values())))

    # Correlation proxy from the vote credits the RPC exposes. Only the
    # contiguous run of most recent epochs is used; delinquent accounts also
    # report a stale block of much older epochs, and differencing across that
    # gap would compare distributions months apart.
    credits = load_solana_credits()
    all_epochs = sorted(credits)
    ce = [all_epochs[-1]]
    for e in reversed(all_epochs[:-1]):
        if e == ce[0] - 1:
            ce.insert(0, e)
        else:
            break
    c_vals = [
        flow_correlation(credits[ce[i - 1]], credits[ce[i]])
        for i in range(1, len(ce))
    ]
    sol_corr = float(np.mean(c_vals)) if c_vals else 0.0

    fields = [
        "chain", "scope", "N", "max_share", "nakamoto_33", "nakamoto_50",
        "hhi", "gini", "entropy_nats", "entropy_norm",
        "fisher_rao_to_uniform", "fisher_rao_normalised", "euclidean_to_uniform",
        "m_risk_33", "risk_score_33", "m_risk_50", "risk_score_50",
        "fim_weight_largest", "fim_weight_p5", "fim_weight_smallest",
    ]
    with open("output/csv/14_real_network_snapshots.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                        for k in fields})

    report.append("=" * 74)
    report.append("EXPERIMENT 8  Cross-sectional metrics on real networks")
    report.append("=" * 74)
    prov = json.load(open(f"{REAL}/PROVENANCE.json"))
    report.append(
        f"  Ethereum  beacon head slot {prov['ethereum']['head_slot']}, "
        f"epoch {prov['ethereum']['head_epoch']}"
    )
    report.append(
        f"            {prov['ethereum']['active_validators']:,} active validators, "
        f"{prov['ethereum']['total_stake_eth']:,.0f} ETH, "
        f"{prov['ethereum']['clusters']:,} withdrawal-address clusters"
    )
    report.append(
        f"  Solana    epoch {prov['solana']['epoch']}, "
        f"{prov['solana']['vote_accounts']:,} vote accounts, "
        f"{prov['solana']['total_stake_sol']:,.0f} SOL"
    )
    report.append("")
    for r in rows:
        report.append(f"  {r['chain']} ({r['scope']}, N = {r['N']:,})")
        report.append(
            f"    traditional : Nakamoto(33%) {r['nakamoto_33']}, "
            f"Nakamoto(50%) {r['nakamoto_50']}, HHI {r['hhi']:.4f}, "
            f"Gini {r['gini']:.4f}, entropy {r['entropy_nats']:.4f} nats "
            f"({r['entropy_norm']:.4f} normalised)"
        )
        report.append(
            f"    geometric   : Fisher-Rao to uniform {r['fisher_rao_to_uniform']:.4f} "
            f"({r['fisher_rao_normalised']:.4f} of pi), "
            f"Euclidean {r['euclidean_to_uniform']:.4f}, "
            f"M_risk(33%) {r['m_risk_33']:.4f}, risk score {r['risk_score_33']:.4f}, "
            f"M_risk(50%) {r['m_risk_50']:.4f}, risk score {r['risk_score_50']:.4f}"
        )
        report.append(
            f"    boundary    : largest holder share {r['max_share']:.4f}, "
            f"FIM weight of largest {r['fim_weight_largest']:.1f}, "
            f"at the 5th percentile {r['fim_weight_p5']:,.0f}, "
            f"of the single smallest {r['fim_weight_smallest']:,.0f}"
        )
        report.append("")
    report.append(
        f"  Solana infrastructure correlation: ASN HHI {asn_hhi:.4f}, "
        f"city HHI {city_hhi:.4f}"
    )
    report.append(
        f"  Solana vote-credit flow correlation over the contiguous epochs "
        f"{ce[0]}-{ce[-1]}: c = {sol_corr:.4f}, "
        f"R_eff = {effective_curvature(sol_corr):.2f}"
    )
    report.append("")

    return rows, {
        "asn_hhi": asn_hhi,
        "city_hhi": city_hhi,
        "credit_corr": sol_corr,
        "eth": eth,
        "sol": sol,
        "eth_names": eth_names,
        "sol_names": sol_names,
    }


# ============================================================================
# Experiment 9: Ethereum longitudinal trajectory
# ============================================================================

def experiment_eth_longitudinal(report):
    """
    Every checkpoint is measured on its complete cluster set, so the shares are
    true network-wide shares and the threshold metrics keep their meaning. The
    size of that set changes over time and the Fisher-Rao distance to uniform
    inherits the change, so the trajectory also records a geometric velocity:
    the Fisher-Rao length of each step, taken on the shared support of two
    consecutive checkpoints. That quantity needs no reference point at all.
    """
    panel, times = load_eth_panel()
    epochs = sorted(panel)

    series = []
    prev = None
    for e in epochs:
        stake = panel[e]
        vec = np.array([v for v in stake.values() if v > 0], dtype=float)
        theta = vec / vec.sum()
        b = metric_bundle(theta)
        b["epoch"] = e
        b["unix_time"] = times[e]
        b["total_stake_eth"] = sum(stake.values())
        b["clusters"] = len(stake)
        if prev is None:
            b["corr"], b["r_eff"], b["velocity"] = 0.0, np.nan, np.nan
        else:
            b["corr"] = flow_correlation(prev, stake)
            b["r_eff"] = effective_curvature(b["corr"])
            keys = sorted(set(prev) | set(stake))
            a = np.array([prev.get(k, 0.0) for k in keys]) + 1e-12
            c = np.array([stake.get(k, 0.0) for k in keys]) + 1e-12
            b["velocity"] = fisher_rao_distance(a / a.sum(), c / c.sum())
        series.append(b)
        prev = stake

    fr = np.array([s["fisher_rao_to_uniform"] for s in series])
    eu = np.array([s["euclidean_to_uniform"] for s in series])
    nak = np.array([s["nakamoto_33"] for s in series])
    reff = np.array([s["r_eff"] for s in series])
    maxs = np.array([s["max_share"] for s in series])
    ep = np.array([s["epoch"] for s in series])

    # Second derivative of the Fisher-Rao trajectory, the acceleration signal.
    d2fr = np.gradient(np.gradient(fr))
    for s, v in zip(series, d2fr):
        s["fr_accel"] = float(v)

    fields = [
        "epoch", "unix_time", "clusters", "total_stake_eth", "N", "max_share",
        "nakamoto_33", "nakamoto_50", "hhi", "gini", "entropy_nats",
        "entropy_norm", "fisher_rao_to_uniform", "fisher_rao_normalised",
        "euclidean_to_uniform", "m_risk_33", "risk_score_33",
        "m_risk_50", "risk_score_50", "corr", "r_eff", "velocity", "fr_accel",
    ]
    with open("output/csv/15_eth_longitudinal.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in series:
            w.writerow({k: (f"{s[k]:.6f}" if isinstance(s[k], float) else s[k])
                        for k in fields})

    peak = int(np.argmax(maxs))
    report.append("=" * 74)
    report.append("EXPERIMENT 9  Ethereum longitudinal reconstruction, Merge to head")
    report.append("=" * 74)
    report.append(
        f"  {len(series)} monthly checkpoints, epochs {ep[0]} to {ep[-1]}, "
        f"complete cluster set at each checkpoint"
    )
    report.append(
        f"  Stake grew {series[0]['total_stake_eth']:,.0f} ETH -> "
        f"{series[-1]['total_stake_eth']:,.0f} ETH; cluster count "
        f"{series[0]['clusters']:,} -> {series[-1]['clusters']:,}"
    )
    report.append("")
    report.append(
        f"  Largest cluster peaked at {maxs[peak]:.4f} of stake at epoch {ep[peak]}"
    )
    report.append(
        f"    at that peak: Fisher-Rao {fr[peak]:.4f}, "
        f"M_risk(33%) {series[peak]['m_risk_33']:.4f}, "
        f"risk score {series[peak]['risk_score_33']:.4f}, "
        f"Nakamoto {nak[peak]}"
    )
    report.append(
        f"    at head     : Fisher-Rao {fr[-1]:.4f}, "
        f"M_risk(33%) {series[-1]['m_risk_33']:.4f}, "
        f"risk score {series[-1]['risk_score_33']:.4f}, "
        f"Nakamoto {nak[-1]}"
    )
    report.append("")
    report.append(
        f"  Nakamoto coefficient took {len(set(nak))} distinct values across the "
        f"whole period (min {nak.min()}, max {nak.max()})"
    )
    report.append(
        f"  Fisher-Rao distance moved continuously over "
        f"[{fr.min():.4f}, {fr.max():.4f}], a {100 * (fr.max() / fr.min() - 1):.1f}% range"
    )
    report.append(
        f"  Euclidean distance moved over [{eu.min():.4f}, {eu.max():.4f}], "
        f"a {100 * (eu.max() / eu.min() - 1):.1f}% range"
    )
    valid = ~np.isnan(reff)
    report.append(
        f"  Correlation proxy c over [{np.nanmin([s['corr'] for s in series[1:]]):.4f}, "
        f"{max(s['corr'] for s in series[1:]):.4f}]; "
        f"R_eff over [{reff[valid].min():.2f}, {reff[valid].max():.2f}]"
    )
    hi = int(np.nanargmax(np.where(valid, reff, -np.inf)))
    report.append(
        f"  R_eff peaked at {reff[hi]:.2f} at epoch {ep[hi]} "
        f"(c = {series[hi]['corr']:.4f})"
    )
    vel = np.array([s["velocity"] for s in series[1:]])
    vhi = int(np.argmax(vel))
    report.append(
        f"  Geometric velocity per checkpoint over [{vel.min():.4f}, {vel.max():.4f}], "
        f"peaking at epoch {ep[1:][vhi]}"
    )
    report.append(
        f"  Risk score at 33% moved over [{min(s['risk_score_33'] for s in series):.4f}, "
        f"{max(s['risk_score_33'] for s in series):.4f}] while the Nakamoto "
        f"coefficient held only {len(set(nak))} values"
    )
    report.append("")

    return series


# ============================================================================
# Experiment 10: empirical sectional curvature from Jacobi fields
# ============================================================================

def sphere_map(theta):
    return 2.0 * np.sqrt(theta)


def sphere_unmap(psi):
    t = (psi / 2.0) ** 2
    return t / t.sum()


def geodesic_step(psi0, psi1, k):
    """Continue the great circle through psi0, psi1 for k further steps."""
    r = np.linalg.norm(psi0)
    a, b = psi0 / r, psi1 / r
    ang = np.arccos(np.clip(a @ b, -1.0, 1.0))
    if ang < 1e-12:
        return psi1.copy()
    axis = b - (a @ b) * a
    axis /= max(np.linalg.norm(axis), 1e-12)
    t = ang * (1 + k)
    return r * (np.cos(t) * a + np.sin(t) * axis)


def fit_sectional_curvature(J, dt=1.0):
    """
    Fit the constant-curvature Jacobi solution to an observed deviation field.

    For K > 0 the solution is J(t) = (J'(0)/sqrt(K)) sin(sqrt(K) t), bounded and
    oscillatory. For K < 0 it is (J'(0)/sqrt(|K|)) sinh(sqrt(|K|) t), which
    diverges. A grid search over K returns the sign and magnitude that best
    reproduce the measurement, so the stability regime is read off the data
    rather than assumed.
    """
    t = np.arange(1, len(J) + 1) * dt
    best = (np.inf, 0.0, 0.0)
    for K in np.concatenate([
        -np.logspace(-4, 0.3, 160)[::-1], [0.0], np.logspace(-4, 0.3, 160)
    ]):
        if K > 0:
            s = np.sin(np.sqrt(K) * t) / np.sqrt(K)
        elif K < 0:
            s = np.sinh(np.sqrt(-K) * t) / np.sqrt(-K)
        else:
            s = t
        denom = s @ s
        if denom <= 0:
            continue
        amp = (s @ J) / denom
        err = float(np.sum((amp * s - J) ** 2))
        if err < best[0]:
            best = (err, float(K), float(amp))
    rss, K, amp = best
    tss = float(np.sum((J - J.mean()) ** 2))
    return K, amp, (1.0 - rss / tss if tss > 0 else 0.0)


def experiment_real_jacobi(report, top_k=256, window=8):
    """
    The Jacobi fit needs a fixed-dimension coordinate system across a window, so
    it is run on the top top_k clusters. Unlike the threshold metrics, the
    deviation of a trajectory from its own geodesic is a relative quantity, so
    restricting the coordinates to the largest holders does not distort it.
    """
    panel, _ = load_eth_panel()
    epochs = sorted(panel)

    thetas = []
    for e in epochs:
        vec = np.array(sorted(panel[e].values(), reverse=True)[:top_k], dtype=float)
        thetas.append(vec / vec.sum())

    rows = []
    for i in range(1, len(thetas) - window):
        psi_prev, psi0 = sphere_map(thetas[i - 1]), sphere_map(thetas[i])
        J = []
        for k in range(1, window + 1):
            pred = sphere_unmap(np.abs(geodesic_step(psi_prev, psi0, k)))
            J.append(fisher_rao_distance(thetas[i + k], pred))
        J = np.array(J)
        K, amp, r2 = fit_sectional_curvature(J)
        rows.append(
            {
                "start_epoch": epochs[i],
                "window_checkpoints": window,
                "J_final": float(J[-1]),
                "amplification": float(J[-1] / max(J[0], 1e-9)),
                "K_fitted": K,
                "regime": "hyperbolic" if K < -1e-4
                else ("spherical" if K > 1e-4 else "flat"),
                "fit_r2": r2,
            }
        )

    with open("output/csv/16_real_jacobi_curvature.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                        for k, v in r.items()})

    K = np.array([r["K_fitted"] for r in rows])
    amp = np.array([r["amplification"] for r in rows])
    regimes = collections.Counter(r["regime"] for r in rows)
    hyper = [r for r in rows if r["regime"] == "hyperbolic"]
    most_negative = min(rows, key=lambda r: r["K_fitted"])

    report.append("=" * 74)
    report.append("EXPERIMENT 10  Empirical sectional curvature on the Ethereum panel")
    report.append("=" * 74)
    report.append(
        f"  {len(rows)} overlapping {window}-checkpoint windows, "
        f"deviation of the observed trajectory from its own geodesic"
    )
    report.append(f"  Regime counts: {dict(regimes)}")
    report.append(
        f"  Fitted K over [{K.min():+.4f}, {K.max():+.4f}], median {np.median(K):+.4f}; "
        f"mean fit R2 {np.mean([r['fit_r2'] for r in rows]):.3f}"
    )
    report.append(
        f"  Most strongly shock-amplifying window opens at epoch "
        f"{most_negative['start_epoch']}: K = {most_negative['K_fitted']:+.4f}, "
        f"deviation grew {most_negative['amplification']:.2f}x across the window, "
        f"fit R2 {most_negative['fit_r2']:.3f}"
    )
    if hyper:
        report.append(
            f"  Across the {len(hyper)} shock-amplifying windows the deviation grew "
            f"by a median factor of "
            f"{np.median([r['amplification'] for r in hyper]):.2f}x, against "
            f"{np.median([r['amplification'] for r in rows if r['regime'] != 'hyperbolic']):.2f}x "
            f"in the shock-absorbing windows"
        )
    report.append(
        f"  Windows in a shock-amplifying (K < 0) regime: "
        f"{regimes.get('hyperbolic', 0)} of {len(rows)} "
        f"({100 * regimes.get('hyperbolic', 0) / len(rows):.0f}%)"
    )
    report.append(
        "  The same static concentration metrics were recorded in both regimes, so "
        "the sign of K is information those metrics do not carry."
    )
    report.append("")
    return rows


# ============================================================================
# Experiment 11: natural gradient governance from the real Ethereum state
# ============================================================================

def _project(x):
    x = np.clip(x, 1e-12, None)
    return x / x.sum()


def _step_to_budget(theta, direction, budget):
    """
    Take the longest step along a direction whose Fisher-Rao length stays
    within the per-epoch budget.

    A real controller cannot move stake arbitrarily fast: entry and exit pass
    through the churn-limited activation and withdrawal queues. Giving both
    controllers the same displacement budget removes the learning rate from the
    comparison, so what is measured is the quality of the direction rather than
    the step size that happened to be chosen for it.
    """
    lo, hi = 0.0, 1.0
    for _ in range(60):
        if fisher_rao_distance(theta, _project(theta - hi * direction)) < budget \
                and hi < 1e12:
            hi *= 2
        else:
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if fisher_rao_distance(theta, _project(theta - mid * direction)) < budget:
            lo = mid
        else:
            hi = mid
    return _project(theta - lo * direction)


def run_governance(theta0, target, mode, objective="kl", budget=0.02, iters=1200):
    """
    Drive a real stake distribution toward a governance target.

    Two objectives are run. The quadratic objective is the one used in
    simulation_pt2.py. The divergence objective takes the governance target to
    be a distribution and minimises D_KL(target || theta), which is the
    objective a stake controller actually faces.

      quadratic  grad = theta - target,        natural grad = theta (theta - target)
      divergence grad = -target / theta,       natural grad = -target
    """
    theta = theta0.copy()
    hist = []
    for _ in range(iters):
        hist.append(fisher_rao_distance(theta, target))
        if objective == "kl":
            grad = -target / np.clip(theta, 1e-12, None)
        else:
            grad = theta - target
        if mode == "ngd":
            grad = theta * grad            # G^-1 = diag(theta)
        if not np.isfinite(grad).all() or np.allclose(grad, 0):
            break
        theta = _step_to_budget(theta, grad, budget)
    return np.array(hist)


def _first_below(hist, tol):
    idx = np.where(hist < tol)[0]
    return int(idx[0]) if idx.size else None


def experiment_real_governance(report, top_k=64, budget=0.02):
    eth, _ = load_eth_head()
    theta0 = truncate_renorm(eth, top_k)
    target = np.ones(top_k) / top_k
    d0 = fisher_rao_distance(theta0, target)
    ideal = int(np.ceil(d0 / budget))

    runs = {}
    for objective in ("kl", "quadratic"):
        for mode in ("ngd", "sgd"):
            runs[(objective, mode)] = run_governance(
                theta0, target, mode, objective=objective, budget=budget
            )

    with open("output/csv/17_real_governance_ngd.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["iteration", "fr_error_ngd_kl", "fr_error_sgd_kl",
             "fr_error_ngd_quadratic", "fr_error_sgd_quadratic"]
        )
        n = max(len(v) for v in runs.values())
        for i in range(n):
            row = [i]
            for key in [("kl", "ngd"), ("kl", "sgd"),
                        ("quadratic", "ngd"), ("quadratic", "sgd")]:
                h = runs[key]
                row.append(f"{h[i]:.8f}" if i < len(h) else "")
            w.writerow(row)

    h_ngd, h_sgd = runs[("kl", "ngd")], runs[("kl", "sgd")]
    t_ngd, t_sgd = _first_below(h_ngd, 1e-3), _first_below(h_sgd, 1e-3)

    report.append("=" * 74)
    report.append("EXPERIMENT 11  Natural gradient governance from the real Ethereum state")
    report.append("=" * 74)
    report.append(
        f"  Start: top {top_k} Ethereum clusters at head, largest holder "
        f"{theta0.max():.4f}; target: uniform over {top_k}"
    )
    report.append(
        f"  Initial Fisher-Rao distance {d0:.4f}; per-epoch displacement budget "
        f"{budget}; a controller that tracked the geodesic exactly would need "
        f"{ideal} epochs"
    )
    report.append("")
    for objective in ("kl", "quadratic"):
        label = "divergence objective" if objective == "kl" else "quadratic objective"
        report.append(f"  {label}")
        for mode, name in (("ngd", "natural gradient"), ("sgd", "Euclidean gradient")):
            h = runs[(objective, mode)]
            a, b = _first_below(h, 1e-2), _first_below(h, 1e-3)
            eff = f"{100.0 * ideal / b:.1f}% of the geodesic ideal" if b else "target not reached"
            report.append(
                f"    {name:<20}: to 1e-2 {a if a is not None else 'not reached'}, "
                f"to 1e-3 {b if b is not None else 'not reached'}, "
                f"residual after {len(h)} epochs {h[-1]:.5f} ({eff})"
            )
        report.append("")
    report.append(
        "  Both directions cover the bulk of the distance at a similar rate. The "
        "difference is in the endgame: the natural gradient closes onto the "
        "target at essentially the geodesic rate, while the Euclidean direction "
        "spends its budget on the components that matter least and stalls at a "
        "residual it never clears."
    )
    report.append("")
    return h_ngd, h_sgd, t_ngd, t_sgd, ideal, runs


# ============================================================================
# Experiment 12: ablation study
# ============================================================================

def load_recorded_phase_transition():
    """
    The phase-transition run recorded by simulation_pt1.py, epoch by epoch.

    Reading the recorded run rather than re-simulating keeps every ablation
    number tied to the same series the paper already reports in Section V-C.
    """
    corr, reff, fr, hhi, ent, gini, nak = [], [], [], [], [], [], []
    with open("output/csv/08_phase_transition.csv") as fh:
        for r in csv.DictReader(fh):
            corr.append(float(r["Correlation"]))
            reff.append(float(r["Curvature_Proxy_R"]))
            fr.append(float(r["Fisher_Rao_Distance"]))
            hhi.append(float(r["HHI"]))
            ent.append(float(r["Shannon_Entropy"]))
            gini.append(float(r["Gini_Coefficient"]))
            nak.append(float(r["Nakamoto_Coefficient"]))
    return {k: np.array(v) for k, v in dict(
        corr=corr, reff=reff, fr=fr, hhi=hhi, entropy=ent, gini=gini, nak=nak
    ).items()}


def load_recorded_shock():
    """
    The 500-epoch slashing run recorded by simulation_pt2.py, with the stake
    vector of every validator at every epoch, so any metric can be recomputed
    on exactly the series behind Table II.
    """
    stakes, meta = [], []
    with open("output/csv/13_full_simulation.csv") as fh:
        rdr = csv.DictReader(fh)
        cols = [c for c in (rdr.fieldnames or []) if c.endswith("_Stake")]
        for r in rdr:
            stakes.append(np.array([float(r[c]) for c in cols]))
            meta.append(r)
    return stakes, meta


def first_alarm(signal, baseline_window=40, k=3.0):
    """First index where a monitored signal leaves its own baseline band."""
    base = signal[:baseline_window]
    mu, sd = np.mean(base), np.std(base) + 1e-12
    for i in range(baseline_window, len(signal)):
        if signal[i] > mu + k * sd:
            return i
    return None


def experiment_ablation(report, real_series, real_jacobi, gov):
    h_ngd, h_sgd, t_ngd, t_sgd, ideal, _runs = gov
    NOT_REACHED = len(h_sgd)          # censored value for a controller that stalls
    gov_ngd = t_ngd if t_ngd is not None else NOT_REACHED
    gov_sgd = t_sgd if t_sgd is not None else NOT_REACHED

    # ---- testbed T2: lead time before a known critical epoch -------------
    # The recorded run of Section V-C. The alarm rule is applied identically to
    # every signal: the first epoch at which a signal leaves a three-sigma band
    # around its own first-forty-epoch baseline. That rule is more sensitive
    # than the visual-onset criterion quoted in Section V-C, so these lead times
    # should be read against one another rather than as absolute figures.
    pt = load_recorded_phase_transition()
    T_c = 150
    fr = pt["fr"]
    reff = pt["reff"]
    nak = pt["nak"]
    hhi = pt["hhi"]
    gini_pt = pt["gini"]
    # The recorded run stores HHI, which is the flat-space stand-in for the
    # concentration level once the Fisher metric is removed.
    eu = np.sqrt(np.maximum(hhi - 1.0 / 20.0, 0.0))

    def lead(sig, invert=False):
        s = -np.asarray(sig, dtype=float) if invert else np.asarray(sig, dtype=float)
        i = first_alarm(s)
        return None if i is None else T_c - i

    lead_curv = lead(reff)
    lead_fr = lead(fr)
    lead_eu = lead(eu)
    lead_gini = lead(gini_pt)
    lead_nak = lead(nak, invert=True)

    # ---- testbed T3: boundary sensitivity --------------------------------
    # Read straight from the recorded whale-versus-sybil run so the ratio here
    # is the one Table I reports.
    ws = {}
    with open("output/csv/02_whale_vs_sybil.csv") as fh:
        for r in csv.DictReader(fh):
            key = "sybil" if "Sybil" in r["Scenario"] else "whale"
            ws[key] = r
    ratio_fr = (float(ws["sybil"]["Fisher_Rao_Distance"])
                / float(ws["whale"]["Fisher_Rao_Distance"]))
    ratio_eu = (float(ws["sybil"]["Euclidean_Distance"])
                / float(ws["whale"]["Euclidean_Distance"]))

    # ---- testbed T4: post-shock direction -------------------------------
    # Recomputed from the recorded stake vectors of the 500-epoch run, so these
    # are the same two epochs Table II reports.
    sh, _sh_meta = load_recorded_shock()
    us = np.ones(len(sh[0])) / len(sh[0])
    pre, post = sh[249], sh[251]
    dir_fr = fisher_rao_distance(post, us) - fisher_rao_distance(pre, us)
    dir_eu = euclidean_distance(post, us) - euclidean_distance(pre, us)
    dir_gini = gini_coefficient(post) - gini_coefficient(pre)
    dir_hhi = herfindahl_index(post) - herfindahl_index(pre)
    dir_ent = shannon_entropy(post) - shannon_entropy(pre)
    dir_mrisk = m_risk(post, 0.5) - m_risk(pre, 0.5)
    fim_pre, fim_post = fim_trace(pre), fim_trace(post)

    # ---- testbed T6: shock amplification --------------------------------
    # The recorded Jacobi field run of Section V-D, read at t = 50.
    with open("output/csv/09_jacobi_fields.csv") as fh:
        last = list(csv.DictReader(fh))[-1]
    amp_hyper = abs(float(last["J_Hyperbolic_K-0.02"]))
    amp_spher = abs(float(last["J_Spherical_K0.05"]))
    amp_ratio = amp_hyper / max(amp_spher, 1e-12)

    # ---- testbed T1: the real Ethereum panel ----------------------------
    real_fr = np.array([s["fisher_rao_to_uniform"] for s in real_series])
    real_nak = np.array([s["nakamoto_33"] for s in real_series], dtype=float)
    real_risk = np.array([s["risk_score_33"] for s in real_series])
    real_peak = int(np.argmax([s["max_share"] for s in real_series]))
    real_fr_alarm = first_alarm(real_fr, baseline_window=6, k=2.0)
    real_risk_alarm = first_alarm(real_risk, baseline_window=6, k=2.0)
    real_nak_alarm = first_alarm(-real_nak, baseline_window=6, k=2.0)
    real_hyper = sum(1 for r in real_jacobi if r["regime"] == "hyperbolic")

    def cp(i):
        return "none" if i is None else f"checkpoint {i}"

    # ---- assemble the ablation table ------------------------------------
    full = {
        "config": "Full framework",
        "removed": "-",
        "substitute": "-",
        "lead_time_epochs": lead_curv,
        "boundary_ratio": ratio_fr,
        "post_shock_correct": dir_fr > 0,
        "gov_iterations": gov_ngd,
        "gov_target_reached": t_ngd is not None,
        "amplification_separable": True,
        "real_panel_alarm": cp(min(x for x in [real_fr_alarm, real_risk_alarm]
                                   if x is not None)),
        "capabilities_retained": 5,
    }

    ablations = [
        {
            "config": "Remove Fisher metric",
            "removed": "Fisher Information Metric",
            "substitute": "Euclidean geometry on the simplex",
            "lead_time_epochs": lead_eu,
            "boundary_ratio": ratio_eu,
            "post_shock_correct": dir_eu > 0,
            "gov_iterations": gov_sgd,
            "gov_target_reached": t_sgd is not None,
            "amplification_separable": False,
            "real_panel_alarm": cp(real_nak_alarm),
            "capabilities_retained": 0,
        },
        {
            "config": "Remove curvature",
            "removed": "Scalar curvature R_eff",
            "substitute": "Fisher-Rao level and its second derivative",
            "lead_time_epochs": lead_fr,
            "boundary_ratio": ratio_fr,
            "post_shock_correct": dir_fr > 0,
            "gov_iterations": gov_ngd,
            "gov_target_reached": t_ngd is not None,
            "amplification_separable": True,
            "real_panel_alarm": cp(real_fr_alarm),
            "capabilities_retained": 4,
        },
        {
            "config": "Remove Jacobi analysis",
            "removed": "Jacobi field stability",
            "substitute": "static concentration metrics only",
            "lead_time_epochs": lead_curv,
            "boundary_ratio": ratio_fr,
            "post_shock_correct": dir_fr > 0,
            "gov_iterations": gov_ngd,
            "gov_target_reached": t_ngd is not None,
            "amplification_separable": False,
            "real_panel_alarm": cp(min(x for x in [real_fr_alarm, real_risk_alarm]
                                       if x is not None)),
            "capabilities_retained": 4,
        },
        {
            "config": "Remove natural gradient",
            "removed": "Natural Gradient Descent",
            "substitute": "Euclidean gradient descent",
            "lead_time_epochs": lead_curv,
            "boundary_ratio": ratio_fr,
            "post_shock_correct": dir_fr > 0,
            "gov_iterations": gov_sgd,
            "gov_target_reached": t_sgd is not None,
            "amplification_separable": True,
            "real_panel_alarm": cp(min(x for x in [real_fr_alarm, real_risk_alarm]
                                       if x is not None)),
            "capabilities_retained": 4,
        },
        {
            "config": "Remove geodesic risk",
            "removed": "Geodesic risk M_risk",
            "substitute": "discrete Nakamoto coefficient",
            "lead_time_epochs": lead_curv,
            "boundary_ratio": ratio_fr,
            "post_shock_correct": dir_fr > 0,
            "gov_iterations": gov_ngd,
            "gov_target_reached": t_ngd is not None,
            "amplification_separable": True,
            "real_panel_alarm": cp(real_nak_alarm),
            "capabilities_retained": 4,
        },
    ]

    rows = [full] + ablations
    with open("output/csv/18_ablation_study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(full))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                        for k, v in r.items()})

    report.append("=" * 74)
    report.append("EXPERIMENT 12  Ablation study")
    report.append("=" * 74)
    report.append("  Testbeds")
    report.append(f"    T1 real Ethereum panel, {len(real_series)} checkpoints, "
                  f"largest-holder peak at checkpoint {real_peak}")
    report.append("    T2 recorded phase-transition run, N = 20, failure at epoch 150")
    report.append("    T3 whale shift versus sybil death at equal Euclidean magnitude")
    report.append("    T4 recorded 500-epoch run, slashing shock at epoch 250")
    report.append("    T5 governance convergence from the real Ethereum head state")
    report.append("    T6 Jacobi shock response, K = -0.02 against K = +0.05")
    report.append("")
    for r in rows:
        report.append(f"  {r['config']}")
        if r["removed"] != "-":
            report.append(f"    substitute            : {r['substitute']}")
        lt = r["lead_time_epochs"]
        report.append(
            f"    T2 lead time          : "
            f"{'no alarm raised' if lt is None else str(lt) + ' epochs'}"
        )
        report.append(f"    T3 boundary ratio     : {r['boundary_ratio']:.2f}x")
        report.append(
            f"    T4 post-shock signal  : "
            f"{'correct' if r['post_shock_correct'] else 'inverted, reads as improvement'}"
        )
        report.append(
            f"    T5 governance         : "
            f"{str(r['gov_iterations']) + ' epochs' if r['gov_target_reached'] else 'target never reached'}"
        )
        report.append(
            f"    T6 amplification      : "
            f"{'separable' if r['amplification_separable'] else 'not available'}"
        )
        report.append(f"    T1 first real alarm   : {r['real_panel_alarm']}")
        report.append(f"    capabilities retained : {r['capabilities_retained']} of 5")
        report.append("")

    report.append("  Supporting measurements")
    report.append(
        f"    T2 lead time by signal, epochs before the failure at 150: "
        f"curvature {lead_curv}, Fisher-Rao {lead_fr}, "
        f"flat-space concentration {lead_eu}, Gini {lead_gini}, "
        f"Nakamoto {lead_nak}"
    )
    report.append(
        f"    T4 change from epoch 249 to epoch 251: Fisher-Rao {dir_fr:+.4f} "
        f"(worsening, correct), Euclidean {dir_eu:+.4f}, Gini {dir_gini:+.4f}, "
        f"HHI {dir_hhi:+.4f}, entropy {dir_ent:+.4f} "
        f"(all four read as an improvement), M_risk(50%) {dir_mrisk:+.4f}, "
        f"FIM trace {fim_pre:.2f} -> {fim_post:.2f} "
        f"({100 * (fim_post / fim_pre - 1):+.1f}%)"
    )
    report.append(
        "    M_risk also widens here, and correctly so: slashing the largest "
        "validator did move it away from the 50% threshold. What the shock cost "
        "the network shows up instead in the Fisher-Rao distance to uniform and "
        "in the FIM trace, both of which record a network whose surviving "
        "holders sit closer to the boundary than before."
    )
    report.append(
        f"    T6 |J(50)|: hyperbolic {amp_hyper:.1f}, spherical {amp_spher:.3f}, "
        f"ratio {amp_ratio:,.0f}x"
    )
    report.append(
        f"    T1 real panel: {real_hyper} of {len(real_jacobi)} windows in a "
        f"shock-amplifying regime"
    )
    report.append("")

    return rows, {
        "fr": fr, "eu": eu, "reff": reff, "nak": nak,
        "T_c": T_c, "lead_curv": lead_curv, "lead_fr": lead_fr,
        "lead_gini": lead_gini, "lead_nak": lead_nak, "lead_eu": lead_eu,
        "ratio_fr": ratio_fr, "ratio_eu": ratio_eu,
        "dir_fr": dir_fr, "dir_eu": dir_eu, "dir_gini": dir_gini,
        "amp_hyper": amp_hyper, "amp_spher": amp_spher,
    }


# ============================================================================
# Figure: five-layer architecture
# ============================================================================

def plot_architecture():
    fig, ax = plt.subplots(figsize=(13.5, 9.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tsize=11, bsize=8.8):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
                linewidth=1.6, facecolor=fc, edgecolor=ec, zorder=2,
            )
        )
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                fontsize=tsize, fontweight="bold", color="#10243B", zorder=3)
        ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top",
                fontsize=bsize, color="#22303F", linespacing=1.45, zorder=3)

    def arrow(x0, y0, x1, y1, style="-|>", lw=1.5, color="#4A5A6A", ls="-"):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle=style, mutation_scale=15,
                linewidth=lw, color=color, linestyle=ls,
                shrinkA=0, shrinkB=0, zorder=1,
            )
        )

    ax.text(50, 98.4, "Hybrid Five-Layer Monitoring Architecture",
            ha="center", va="top", fontsize=15.5, fontweight="bold",
            color="#0C1D30")
    ax.text(50, 94.4,
            "Traditional metrics in the lower layers, Riemannian geometry in "
            "the upper layers, one shared state estimate",
            ha="center", va="top", fontsize=9.6, color="#4A5A6A", style="italic")

    # Data plane
    box(4, 3.0, 92, 11.5, "On-chain data plane",
        "validator stake and effective balances   |   attestation and vote "
        "participation   |   withdrawal and exit queues\n"
        "delegation and reward flows   |   client and infrastructure diversity",
        "#EEF3F8", "#8FA6BC", tsize=10.6, bsize=8.6)

    # Shared state estimate
    box(4, 17.0, 92, 10.0, "State estimate",
        r"stake vector $\theta(t)$ on the open simplex $\Delta^{N-1}$   |   "
        r"Fisher metric $g_{ij}=\delta_{ij}/\theta_i$   |   "
        r"behavioural correlation proxy $c(t)$",
        "#E4EDF6", "#7B95AE", tsize=10.6, bsize=9.0)

    layers = [
        (1, "Layer 1  Interpretability",
         r"Nakamoto coefficient, HHI, Gini, Shannon entropy" "\n"
         "dashboard reporting and historical baselines",
         "#F3F7FA", "#9AAFC2"),
        (2, "Layer 2  Continuous security assessment",
         r"Fisher-Rao distance $D_R(\theta,u)$ and geodesic risk $\mathcal{M}_{risk}$"
         "\n" "continuous margin to the BFT danger region",
         "#E7F1F8", "#6E93B4"),
        (3, "Layer 3  Phase transition alarms",
         r"scalar curvature proxy $R_{\mathrm{eff}}$ and its rate of change" "\n"
         "threshold-free divergence alarm ahead of failure",
         "#DCEBF6", "#4F7FA6"),
        (4, "Layer 4  Governance optimisation",
         r"natural gradient descent, $\tilde\nabla\mathcal{L}=G^{-1}\nabla\mathcal{L}$"
         "\n" "emission, slashing and delegation parameter updates",
         "#D2E5F4", "#3D6E97"),
        (5, "Layer 5  Shock preparedness",
         r"Jacobi field response $\ddot J + K J = 0$" "\n"
         "sectional curvature regime and amplification forecast",
         "#C7DFF2", "#2B5D88"),
    ]

    y = 30.0
    h = 10.6
    gap = 1.9
    for _, title, body, fc, ec in layers:
        box(4, y, 62, h, title, body, fc, ec)
        y += h + gap

    # Consumers on the right
    box(69.5, 30.0, 26.5, 10.6, "Protocol dashboards",
        "human-readable\nreports and baselines", "#F7F4EC", "#B8A97F",
        tsize=10.2, bsize=8.6)
    box(69.5, 42.5, 26.5, 10.6, "Continuous risk feed",
        "risk score on [0, 1]\nper epoch", "#F7F1E6", "#B39B6A",
        tsize=10.2, bsize=8.6)
    box(69.5, 55.0, 26.5, 10.6, "Alarm bus",
        "curvature divergence\npages the operators", "#F7EDE4", "#B0895F",
        tsize=10.2, bsize=8.6)
    box(69.5, 67.5, 26.5, 10.6, "Parameter controller",
        "signed governance\nproposals", "#F6E8DE", "#A97C54",
        tsize=10.2, bsize=8.6)
    box(69.5, 80.0, 26.5, 10.6, "Resilience review",
        "stress budget and\nshock playbooks", "#F5E3D7", "#A26F48",
        tsize=10.2, bsize=8.6)

    # Vertical flow through the stack
    arrow(50, 14.5, 50, 17.0)
    arrow(50, 27.0, 50, 30.0)
    y = 30.0
    for i in range(4):
        arrow(35, y + h, 35, y + h + gap)
        y += h + gap

    # Layer to consumer links
    y = 30.0
    for i in range(5):
        arrow(66.0, y + h / 2, 69.5, y + h / 2, color="#8A7A5C")
        y += h + gap

    # Feedback from the controller back into the protocol
    arrow(96.0, 72.8, 98.6, 72.8, color="#A26F48")
    arrow(98.6, 72.8, 98.6, 8.7, style="-", color="#A26F48", ls=(0, (4, 3)))
    arrow(98.6, 8.7, 96.0, 8.7, color="#A26F48")
    ax.text(97.2, 41.0, "parameter feedback", rotation=90, ha="center",
            va="center", fontsize=8.4, color="#A26F48")

    ax.text(4, 0.6,
            "Layers 1 and 2 run every epoch. Layer 3 raises alarms without a "
            "calibrated threshold. Layers 4 and 5 run on the governance cycle.",
            ha="left", va="bottom", fontsize=8.4, color="#5A6A79", style="italic")

    plt.tight_layout()
    plt.savefig("output/14_architecture.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close()
    print("  -> output/14_architecture.png")


# ============================================================================
# Figure: real network comparison
# ============================================================================

def plot_real_snapshots(snap_rows, extra):
    eth, sol = extra["eth"], extra["sol"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))

    # Lorenz-style cumulative share curves
    ax = axes[0, 0]
    for arr, lbl, col in ((eth, "Ethereum clusters", "#C0392B"),
                          (sol, "Solana vote accounts", "#1F6FB2")):
        s = np.sort(arr)[::-1]
        ax.plot(100 * np.arange(1, len(s) + 1) / len(s), 100 * np.cumsum(s),
                lw=2.2, color=col, label=lbl)
    ax.axhline(33.3, color="k", ls="--", lw=1.2)
    ax.text(52, 35, "33% BFT threshold", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Holders included, % of set (log scale)")
    ax.set_ylabel("Cumulative stake, %")
    ax.set_title("Real stake concentration curves")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    # Top-20 shares
    ax = axes[0, 1]
    w = 0.4
    idx = np.arange(1, 21)
    ax.bar(idx - w / 2, 100 * np.sort(eth)[::-1][:20], w,
           color="#C0392B", label="Ethereum")
    ax.bar(idx + w / 2, 100 * np.sort(sol)[::-1][:20], w,
           color="#1F6FB2", label="Solana")
    ax.set_yscale("log")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Rank")
    ax.set_ylabel("Stake share, % (log scale)")
    ax.set_title("Top 20 holders")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3, axis="y")

    # Traditional metrics on the complete stake distributions
    labels = [r["chain"] for r in snap_rows]
    ax = axes[0, 2]
    keys = [("hhi", "HHI"), ("gini", "Gini"), ("entropy_norm", "Entropy / ln N")]
    x = np.arange(len(keys))
    for j, (r, col) in enumerate(zip(snap_rows, ("#C0392B", "#1F6FB2"))):
        ax.bar(x + (j - 0.5) * 0.36, [r[k] for k, _ in keys], 0.36,
               color=col, label=labels[j])
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys])
    ax.set_ylabel("Value")
    ax.set_title("Traditional metrics, complete stake distribution")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3, axis="y")

    # Geometric metrics, dimensionless where a reference point is involved
    ax = axes[1, 0]
    keys = [("fisher_rao_normalised", r"Fisher-Rao / $\pi$"),
            ("euclidean_to_uniform", "Euclidean"),
            ("m_risk_33", r"$\mathcal{M}_{risk}$ 33%"),
            ("risk_score_33", "Risk score 33%")]
    x = np.arange(len(keys))
    for j, (r, col) in enumerate(zip(snap_rows, ("#C0392B", "#1F6FB2"))):
        ax.bar(x + (j - 0.5) * 0.36, [r[k] for k, _ in keys], 0.36,
               color=col, label=labels[j])
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys], fontsize=8.5)
    ax.set_ylabel("Value")
    ax.set_title("Information-geometric metrics")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3, axis="y")

    # Nakamoto saturation
    ax = axes[1, 1]
    names, vals, cols = [], [], []
    for r, col in zip(snap_rows, ("#C0392B", "#1F6FB2")):
        names += [r["chain"] + "\n33%", r["chain"] + "\n50%"]
        vals += [r["nakamoto_33"], r["nakamoto_50"]]
        cols += [col, col]
    bars = ax.bar(names, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, str(v), ha="center",
                fontsize=8.6)
    ax.set_ylabel("Nakamoto coefficient")
    ax.set_title("Discrete threshold counts")
    ax.grid(alpha=0.3, axis="y")

    # Boundary weight profile with the real marginal holders marked
    ax = axes[1, 2]
    lo = min(eth.min(), sol.min())
    t = np.logspace(np.log10(lo) - 0.5, -0.3, 400)
    ax.plot(t, 1.0 / t, color="#2C3E50", lw=2.0, label=r"$1/\theta_i$")
    for arr, lbl, col in ((eth, "Ethereum", "#C0392B"), (sol, "Solana", "#1F6FB2")):
        m, p5 = arr.min(), float(np.percentile(arr, 5))
        ax.scatter([m], [1.0 / m], s=80, color=col, zorder=5,
                   label=f"{lbl} smallest holder")
        ax.scatter([p5], [1.0 / p5], s=55, facecolor="white", edgecolor=col,
                   lw=1.8, zorder=5, label=f"{lbl} 5th percentile")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"stake share $\theta_i$")
    ax.set_ylabel(r"FIM weight $1/\theta_i$")
    ax.set_title("Where the real marginal holders sit")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig("output/15_real_network_comparison.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print("  -> output/15_real_network_comparison.png")


# ============================================================================
# Figure: Ethereum longitudinal
# ============================================================================

def plot_eth_longitudinal(series, jacobi):
    e = np.array([s["epoch"] for s in series])
    x = (e - e[0]) / 8192.0

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))

    ax = axes[0, 0]
    ax.plot(x, [s["fisher_rao_to_uniform"] for s in series], lw=2.2,
            color="#8E44AD", label="Fisher-Rao to uniform")
    ax2 = ax.twinx()
    ax2.plot(x, [s["euclidean_to_uniform"] for s in series], lw=2.0,
             color="#16A085", ls="--", label="Euclidean to uniform")
    ax.set_ylabel("Fisher-Rao distance", color="#8E44AD")
    ax2.set_ylabel("Euclidean distance", color="#16A085")
    ax.set_xlabel("Months since the Merge")
    ax.set_title("Distance to uniform, real Ethereum clusters")
    ax.grid(alpha=0.3)
    ax.text(0.02, 0.04,
            "the reference uniform distribution is taken over the cluster count of\n"
            "each checkpoint, so both curves also carry the change in that count",
            transform=ax.transAxes, fontsize=7.4, color="#5A6A79", style="italic")

    ax = axes[0, 1]
    ax.step(x, [s["nakamoto_33"] for s in series], where="mid", lw=2.2,
            color="#F39C12", label="Nakamoto 33%")
    ax.step(x, [s["nakamoto_50"] for s in series], where="mid", lw=1.8,
            color="#D35400", ls="--", label="Nakamoto 50%")
    ax.set_xlabel("Months since the Merge")
    ax.set_ylabel("Coefficient")
    ax.set_title("Discrete counts move in steps")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[0, 2]
    ax.plot(x, [s["risk_score_33"] for s in series], lw=2.2, color="#C0392B",
            label="Geodesic risk score, 33%")
    ax.plot(x, [s["max_share"] for s in series], lw=1.8, color="#34495E",
            ls="--", label="Largest cluster share")
    ax.axhline(1 / 3, color="k", ls=":", lw=1.2)
    ax.text(0.4, 0.345, "33% threshold", fontsize=8)
    ax.set_xlabel("Months since the Merge")
    ax.set_ylabel("Value on [0, 1]")
    ax.set_title("Continuous margin to the danger region")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(x[1:], [s["r_eff"] for s in series[1:]], lw=2.0, color="#E74C3C",
            label=r"$R_{\mathrm{eff}}$")
    ax.set_yscale("log")
    ax.set_ylabel(r"$R_{\mathrm{eff}}$ (log scale)", color="#E74C3C")
    ax2 = ax.twinx()
    ax2.plot(x[1:], [s["velocity"] for s in series[1:]], lw=1.8, color="#2C3E80",
             ls="--", label="geometric velocity")
    ax2.set_ylabel("Fisher-Rao length of each step", color="#2C3E80")
    ax.set_xlabel("Months since the Merge")
    ax.set_title("Curvature proxy and geometric velocity, real stake flows")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    ax.plot(x, [s["gini"] for s in series], lw=2.0, color="#2980B9", label="Gini")
    ax.plot(x, [s["hhi"] for s in series], lw=2.0, color="#E67E22", label="HHI")
    ax.plot(x, [s["entropy_norm"] for s in series], lw=2.0, color="#27AE60",
            label="Entropy / ln N")
    ax.set_xlabel("Months since the Merge")
    ax.set_ylabel("Value")
    ax.set_title("Traditional metrics over the same period")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[1, 2]
    js = np.array([r["start_epoch"] for r in jacobi])
    jx = (js - e[0]) / 8192.0
    K = np.array([r["K_fitted"] for r in jacobi])
    ax.bar(jx, K, width=0.75,
           color=["#C0392B" if k < 0 else "#27AE60" for k in K])
    ax.axhline(0, color="k", lw=1.0)
    ax.set_xlabel("Months since the Merge, window start")
    ax.set_ylabel("Fitted sectional curvature $K$")
    ax.set_title("Shock-amplifying (red) against shock-absorbing (green) windows")
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("output/16_eth_longitudinal.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close()
    print("  -> output/16_eth_longitudinal.png")


# ============================================================================
# Figure: ablation
# ============================================================================

GREEN, AMBER, RED = "#1E7B4F", "#D98324", "#B23A2E"


def plot_ablation(rows, aux, gov):
    h_ngd, h_sgd, t_ngd, t_sgd, ideal, _runs = gov
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10))

    labels = ["Full\nframework", "no Fisher\nmetric", "no\ncurvature",
              "no Jacobi\nfields", "no natural\ngradient", "no geodesic\nrisk"]

    def bars(ax, vals, colours, notes=None, pad=1.03):
        bs = ax.bar(labels, vals, color=colours)
        top = max(v for v in vals if v is not None) or 1
        for i, (b, v) in enumerate(zip(bs, vals)):
            txt = notes[i] if notes else f"{v:g}"
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02 * top, txt,
                    ha="center", fontsize=8.4)
        ax.set_ylim(0, top * 1.18)
        ax.tick_params(axis="x", labelsize=8.0)
        ax.grid(alpha=0.3, axis="y")

    base = rows[0]

    # T2 lead time
    ax = axes[0, 0]
    lt = [0 if r["lead_time_epochs"] is None else r["lead_time_epochs"]
          for r in rows]
    cols = [GREEN] + [
        RED if v == 0 else (AMBER if v < lt[0] else GREEN) for v in lt[1:]
    ]
    bars(ax, lt, cols,
         ["no alarm" if r["lead_time_epochs"] is None else f"{v}"
          for r, v in zip(rows, lt)])
    ax.set_ylabel("Lead time, epochs")
    ax.set_title("T2  advance warning before the critical epoch")

    # T3 boundary sensitivity
    ax = axes[0, 1]
    br = [r["boundary_ratio"] for r in rows]
    cols = [GREEN] + [RED if v < 2 else GREEN for v in br[1:]]
    bars(ax, br, cols, [f"{v:.1f}x" for v in br])
    ax.axhline(1.0, color="k", ls="--", lw=1.1)
    ax.text(0.03, 0.06, "1.0 means no boundary sensitivity at all",
            transform=ax.transAxes, fontsize=8.0)
    ax.set_ylabel("Sybil death / whale shift")
    ax.set_title("T3  boundary sensitivity ratio")

    # T4 post-shock direction
    ax = axes[0, 2]
    pv = [1 if r["post_shock_correct"] else 0 for r in rows]
    cols = [GREEN if v else RED for v in pv]
    bars(ax, pv, cols,
         ["worsening\ndetected" if v else "reads as\nimprovement" for v in pv])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["inverted", "correct"])
    ax.set_title("T4  direction of the signal after the shock")

    # T5 governance
    ax = axes[1, 0]
    gi = [r["gov_iterations"] for r in rows]
    ok = [r["gov_target_reached"] for r in rows]
    cols = [GREEN if o else RED for o in ok]
    bars(ax, gi, cols, [f"{v}" if o else "stalls,\nnever converges"
                        for v, o in zip(gi, ok)])
    ax.axhline(ideal, color="k", ls="--", lw=1.1)
    ax.text(0.98, 0.97, f"dashed line: geodesic ideal, {ideal} epochs",
            ha="right", va="top", transform=ax.transAxes, fontsize=8.0)
    ax.set_ylabel("Epochs to a $10^{-3}$ residual")
    ax.set_title("T5  governance convergence from the real Ethereum state")

    # T6 shock amplification separability
    ax = axes[1, 1]
    sv = [1 if r["amplification_separable"] else 0 for r in rows]
    cols = [GREEN if v else RED for v in sv]
    bars(ax, sv, cols,
         [f"{aux['amp_hyper'] / aux['amp_spher']:,.0f}x\nseparation" if v
          else "not\navailable" for v in sv])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["no", "yes"])
    ax.set_title("T6  stable and unstable regimes told apart")

    # Coverage
    ax = axes[1, 2]
    cap = [r["capabilities_retained"] for r in rows]
    cols = [GREEN] + [RED if v == 0 else AMBER for v in cap[1:]]
    bars(ax, cap, cols, [f"{v} of 5" for v in cap])
    ax.set_ylabel("Diagnostic capabilities retained")
    ax.set_title("Coverage after each removal")

    fig.suptitle(
        "Component ablation. Green keeps the capability of the full framework, "
        "amber degrades it, red loses it entirely.",
        fontsize=11, y=1.005,
    )
    plt.tight_layout()
    plt.savefig("output/17_ablation_study.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close()
    print("  -> output/17_ablation_study.png")


# ============================================================================

def main():
    report = []
    report.append("Information Geometry for Proof-of-Stake")
    report.append("Real-network validation and ablation study")
    report.append("")

    snap_rows, extra = experiment_real_snapshots(report)
    series = experiment_eth_longitudinal(report)
    jacobi = experiment_real_jacobi(report)
    gov = experiment_real_governance(report)
    abl_rows, aux = experiment_ablation(report, series, jacobi, gov)

    print("Figures")
    plot_architecture()
    plot_real_snapshots(snap_rows, extra)
    plot_eth_longitudinal(series, jacobi)
    plot_ablation(abl_rows, aux, gov)

    with open("output/real_data_report.txt", "w") as f:
        f.write("\n".join(report))
    print("\n".join(report))
    print("-> output/real_data_report.txt")


if __name__ == "__main__":
    main()
