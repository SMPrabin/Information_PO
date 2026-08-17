"""
build_reference_workbooks.py
============================
Writes the two reference spreadsheets that accompany the manuscript:

  output/Formulas_Reference.xlsx   every formula, what it computes, its role
  output/Symbols_Reference.xlsx    every symbol, what it denotes, why it

Both are built from the manuscript and from the code that implements it, so
the "implemented in" column points at a real function rather than a claim.
"""

import os

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

OUT = "output"
os.makedirs(OUT, exist_ok=True)

HEAD_FILL = PatternFill("solid", fgColor="1F3864")
HEAD_FONT = Font(color="FFFFFF", bold=True, size=11)
SECT_FILL = PatternFill("solid", fgColor="D9E2F3")
SECT_FONT = Font(bold=True, size=10, color="1F3864")
BODY_FONT = Font(size=10)
MONO_FONT = Font(size=10, name="Consolas")
THIN = Side(style="thin", color="B4C6E7")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def write_sheet(ws, headers, widths, rows, freeze="A2"):
    ws.append(headers)
    for c, (h, w) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=1, column=c)
        cell.fill, cell.font = HEAD_FILL, HEAD_FONT
        cell.alignment = Alignment(vertical="center", horizontal="left",
                                   wrap_text=True)
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.row_dimensions[1].height = 30

    for row in rows:
        if isinstance(row, str):                       # a section divider
            ws.append([row] + [""] * (len(headers) - 1))
            r = ws.max_row
            ws.merge_cells(start_row=r, start_column=1,
                           end_row=r, end_column=len(headers))
            c = ws.cell(row=r, column=1)
            c.fill, c.font = SECT_FILL, SECT_FONT
            c.alignment = Alignment(vertical="center", horizontal="left")
            ws.row_dimensions[r].height = 20
            continue
        ws.append(list(row))
        r = ws.max_row
        for c in range(1, len(headers) + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = BODY_FONT
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        ws.cell(row=r, column=2).font = MONO_FONT
    ws.freeze_panes = freeze


# ===========================================================================
# Workbook 1: formulas
# ===========================================================================

F_HEADERS = ["#", "Formula", "Name", "What it computes",
             "Role in the paper", "Where it appears", "Implemented in"]
F_WIDTHS = [5, 44, 30, 46, 50, 22, 34]

FORMULAS = [
    "The state space",
    (1, "S_(N-1) = { theta in R^N : theta_i > 0, sum_i theta_i = 1 }",
     "Probability simplex",
     "The set of all valid stake distributions over N validators: every share "
     "positive, all shares summing to one.",
     "The object the whole paper is about. Security is treated as a question "
     "of where a network sits on this set, not which side of a threshold it "
     "falls on.",
     "Eq. (1), Sec. II-A", "-"),

    (2, "psi_i = 2 * sqrt(theta_i)",
     "Spherical isometry map",
     "Sends a point of the simplex to a point on the positive orthant of the "
     "radius-2 sphere.",
     "Turns the curved simplex into a sphere, where geodesics are great-circle "
     "arcs. This is what makes the Fisher-Rao distance computable in closed "
     "form.",
     "Sec. III-B, Thm. 1", "simulation_pt1.simplex_to_sphere"),

    "Traditional decentralisation metrics",
    (3, "k = min { k : sum_(i=1..k) theta_sigma(i) > tau }",
     "Nakamoto coefficient",
     "The fewest validators whose combined stake passes the threshold tau, "
     "with sigma sorting stakes in decreasing order.",
     "The field's standard measure, and the paper's main foil: it is an "
     "integer, so it stays flat while risk builds and jumps only at a "
     "crossing.",
     "Def. 1, Sec. II-B", "real_data_validation.nakamoto_coefficient"),

    (4, "HHI(theta) = sum_i theta_i^2",
     "Herfindahl-Hirschman Index",
     "Sum of squared shares. Ranges from 1/N at perfect equality to 1 at "
     "monopoly.",
     "Continuous concentration baseline. Responds roughly linearly, so it "
     "misses the acceleration near a boundary.",
     "Def. 2, Sec. II-B", "real_data_validation.herfindahl_index"),

    (5, "G(theta) = 2*sum_i(i*theta_sigma(i)) / (N*sum_i theta_sigma(i)) "
        "- (N+1)/N",
     "Gini coefficient",
     "Standard inequality measure on [0, 1] over the sorted stake vector.",
     "Inequality baseline. Section VI shows it inverting after a shock, "
     "reporting a damaged network as improved.",
     "Def. 3, Sec. II-B", "real_data_validation.gini_coefficient"),

    (6, "H(theta) = - sum_i theta_i * ln(theta_i)",
     "Shannon entropy",
     "Dispersion of the stake distribution in nats; maximal at uniform.",
     "Diversity baseline. Also inverts after the slashing shock.",
     "Sec. II-B, Table III", "real_data_validation.shannon_entropy"),

    (7, "H(theta) / ln(N)",
     "Normalised entropy",
     "Entropy divided by its maximum, giving a number on [0, 1].",
     "Added in this revision so Ethereum and Solana can be compared despite "
     "differing by two orders of magnitude in validator count.",
     "Table II, Sec. V-G", "real_data_validation.metric_bundle"),

    "The Fisher geometry",
    (8, "g_ij(theta) = E[ (d log p(x;theta)/d theta_i) "
        "* (d log p(x;theta)/d theta_j) ]",
     "Fisher Information Metric",
     "The covariance of the score function: the unique metric on a family of "
     "probability distributions invariant under sufficient statistics.",
     "The single object every other result follows from. Chentsov's theorem "
     "makes it the only invariant choice, so the geometry cannot be accused "
     "of being an arbitrary modelling decision.",
     "Eq. (2), Sec. II-C", "real_data_validation (metric definitions)"),

    (9, "g_ij(theta) = delta_ij / theta_i", "FIM on the simplex",
     "The metric specialised to a categorical distribution: diagonal, with "
     "each weight the reciprocal of that validator's share.",
     "The source of boundary amplification. A validator at 1% carries a "
     "weight 100 times larger than one at 100%.",
     "Sec. III-A", "simulation_pt1.compute_fisher_metric"),

    (10, "ds^2 = sum_i (d theta_i)^2 / theta_i", "Fisher line element",
     "Infinitesimal squared distance on the staking manifold.",
     "States the asymmetry directly: the same absolute change in stake costs "
     "more the closer a validator sits to zero.",
     "Eq. (3), Sec. III-A", "-"),

    (11, "ds^2 >= delta^2 / epsilon", "Boundary amplification bound",
     "Lower bound on the displacement caused by a perturbation of size delta "
     "at a validator holding epsilon; diverges as epsilon goes to zero.",
     "Proposition 1, the formal statement behind the Whale-Sybil result.",
     "Prop. 1, Sec. III-A", "-"),

    (12, "tr(G) = sum_i 1 / theta_i", "FIM trace",
     "Total geometric sensitivity of the current configuration.",
     "A single fragility number. It rose 70.4% across the slashing shock while "
     "four traditional metrics reported an improvement.",
     "Table III, Sec. VI", "real_data_validation.fim_trace"),

    "Distances",
    (13, "rho(theta, phi) = sum_i sqrt(theta_i * phi_i)",
     "Bhattacharyya coefficient",
     "Overlap between two stake distributions, from 0 to 1.",
     "The quantity the Fisher-Rao distance is built from.",
     "Sec. III-C", "inside fisher_rao_distance"),

    (14, "D_R(theta, phi) = 2 * arccos( rho(theta, phi) )",
     "Fisher-Rao distance",
     "Geodesic arc length between two stake distributions on the sphere the "
     "simplex maps to. Zero when identical, maximum pi at disjoint support.",
     "The paper's continuous centralisation metric. Unlike KL it is symmetric "
     "and obeys the triangle inequality, so it is a true metric.",
     "Eq. (4), Sec. III-C", "real_data_validation.fisher_rao_distance"),

    (15, "D_R(theta, u) / pi", "Normalised Fisher-Rao distance",
     "Distance to the uniform distribution as a fraction of the maximum.",
     "Added in this revision for the same cross-network comparison reason as "
     "normalised entropy.",
     "Table II, Sec. V-G", "real_data_validation.metric_bundle"),

    (16, "D_R(theta(t-1), theta(t))", "Geometric velocity",
     "Fisher-Rao length of a single step along the observed trajectory.",
     "Added in this revision. It needs no reference point, so unlike the "
     "distance to uniform it is unaffected by the validator set changing "
     "size over the four years of Ethereum history.",
     "Sec. V-G, Fig. 13", "real_data_validation.experiment_eth_longitudinal"),

    (17, "d_E(theta, phi) = sqrt( sum_i (theta_i - phi_i)^2 )",
     "Euclidean distance",
     "Ordinary straight-line distance, treating the simplex as flat.",
     "The comparison baseline throughout. It is what a monitoring system "
     "implicitly uses when it treats all stake changes alike.",
     "Sec. II-B, Table I", "real_data_validation.euclidean_distance"),

    "Risk",
    (18, "C_tau = { phi in S_(N-1) : max_i phi_i > tau }",
     "Danger region",
     "The part of the simplex where some single validator exceeds the "
     "threshold tau.",
     "Makes the BFT failure condition a region of the manifold, so distance "
     "to it becomes meaningful.",
     "Eq. (6), Sec. IV-B", "-"),

    (19, "M_risk(theta; tau) = min over phi in boundary(C_tau) of "
         "D_R(theta, phi)",
     "Geodesic distance to singularity",
     "Shortest Fisher-Rao path from the current state to the danger region.",
     "Converts a yes/no threshold into a continuous margin, which is the "
     "paper's central practical claim.",
     "Eq. (7), Sec. IV-B", "real_data_validation.m_risk"),

    (20, "S_risk = 1 - M_risk(theta; tau) / M_risk(u; tau)",
     "Geodesic risk score",
     "M_risk rescaled onto [0, 1] against its value at the uniform "
     "distribution: 0 is maximally safe, 1 means the danger region has been "
     "entered.",
     "Added in this revision, and it answers the paper's own interpretability "
     "limitation: a governance participant can read a 0-to-1 score.",
     "Table II, Sec. V-G", "real_data_validation.geodesic_risk_score"),

    "Curvature and stability",
    (21, "R_eff(t) = 1 / (1 - c(t) + epsilon)",
     "Effective scalar curvature proxy",
     "Diverges as the behavioural correlation c(t) approaches one.",
     "The early-warning signal. It gave the longest lead time of any "
     "component in the ablation.",
     "Eq. (8), Sec. IV-C", "real_data_validation.effective_curvature"),

    (22, "c(t) = 1 - H(inflow shares) / ln(number of receivers)",
     "Behavioural correlation proxy",
     "One minus the normalised entropy of the stake that arrived between two "
     "observations, viewed as a distribution over who received it. Near 0 "
     "when inflow spreads widely, near 1 when one holder absorbs it.",
     "Added in this revision. The paper defined c(t) abstractly; this makes it "
     "estimable from on-chain data, which is what let curvature be computed "
     "on Ethereum and Solana at all.",
     "Sec. IV-F", "real_data_validation.flow_correlation"),

    (23, "D^2 J / dt^2 + Riem(J, gamma') gamma' = 0",
     "Jacobi equation",
     "Governs how a small perturbation to a trajectory grows or decays on a "
     "curved manifold.",
     "Brings shock response into the framework; no traditional PoS metric has "
     "an analogue.",
     "Eq. (5), Sec. III-D", "-"),

    (24, "J'' + K J = 0",
     "Jacobi equation at constant curvature",
     "The same equation for constant sectional curvature K. Positive K gives "
     "bounded oscillation; negative K gives exponential divergence.",
     "The stability test. Two networks with identical static metrics separated "
     "by roughly three thousand times in shock response.",
     "Sec. III-D, V-D", "simulation_pt2 (Jacobi field run)"),

    (25, "J(t) = (J'(0)/sqrt(K)) sin(sqrt(K) t), or sinh for K < 0",
     "Fitted Jacobi solution",
     "Closed-form deviation field, fitted to the observed departure of a real "
     "trajectory from its own geodesic to recover K.",
     "Added in this revision. It is how sectional curvature was measured on "
     "real Ethereum data instead of assumed.",
     "Sec. V-G", "real_data_validation.fit_sectional_curvature"),

    "Governance",
    (26, "theta_(t+1) = theta_t - eta * grad L(theta_t)",
     "Euclidean gradient descent",
     "Standard update, treating every direction in parameter space as equally "
     "costly.",
     "The governance baseline the natural gradient is measured against.",
     "Eq. (9), Sec. IV-D", "simulation_pt2.simulate_ngd_vs_sgd"),

    (27, "theta_(t+1) = theta_t - eta * G^-1(theta_t) * grad L(theta_t)",
     "Natural gradient descent",
     "Steepest descent with respect to the Fisher metric rather than the flat "
     "metric.",
     "The framework's governance controller. Under a shared displacement "
     "budget it tracked the geodesic to within 1.3% from the live Ethereum "
     "state, where the Euclidean direction stalled.",
     "Eq. (10), Sec. IV-D", "real_data_validation.run_governance"),

    (28, "natural grad_i L = theta_i * dL/d theta_i",
     "Natural gradient on the simplex",
     "The update above with G^-1 = diag(theta), so each component is scaled by "
     "the stake that holds it.",
     "Explains why the natural gradient does not push marginal validators "
     "toward zero: their steps shrink with their stake.",
     "Sec. IV-D", "real_data_validation.run_governance"),

    (29, "x_i' = x_i (f_i - f_mean)",
     "Replicator equation",
     "Evolutionary dynamics: a strategy grows in proportion to how far its "
     "fitness exceeds the mean.",
     "Equal to natural gradient flow under the Shahshahani metric, which is "
     "the paper's argument that staking markets already perform natural "
     "gradient optimisation.",
     "Sec. IV-D, V-F", "simulation_pt2 (replicator run)"),

    (30, "step scaled so D_R(theta, theta_next) = budget",
     "Equal-displacement budget",
     "Rescales each controller's step so both move the same Fisher-Rao "
     "distance per epoch.",
     "Added in this revision. It removes the learning rate from the NGD "
     "comparison so what is measured is the quality of the direction, not a "
     "step size chosen to favour one method.",
     "Sec. V-G", "real_data_validation._step_to_budget"),

    "Detection rules",
    (31, "alarm at first t where signal(t) > mean(baseline) "
         "+ 3 * sd(baseline)",
     "Baseline alarm rule",
     "Fires when a monitored signal leaves a three-sigma band around its own "
     "early history.",
     "Added in this revision. Applying one rule to every signal is what makes "
     "the ablation lead times comparable to each other.",
     "Sec. VII", "real_data_validation.first_alarm"),

    (32, "ratio = D_R(sybil pair) / D_R(whale pair)",
     "Boundary sensitivity ratio",
     "How much larger a marginal validator's death registers than a cosmetic "
     "move by a dominant one, at equal Euclidean magnitude.",
     "The headline asymmetry: 9.02 under Fisher-Rao, 0.99 under Euclidean.",
     "Table I, Sec. V-A", "real_data_validation (T3 testbed)"),
]


# ===========================================================================
# Workbook 2: symbols
# ===========================================================================

S_HEADERS = ["Symbol", "Name", "What it denotes", "Why this symbol",
             "First appears", "Notes"]
S_WIDTHS = [12, 30, 46, 50, 20, 40]

SYMBOLS = [
    "Greek letters, the state and its parameters",
    ("theta", "Theta",
     "The stake vector, one share per validator, normalised to sum to one.",
     "Theta is the standard letter for the parameter of a statistical model, "
     "and the whole point of the paper is to treat the stake distribution as "
     "exactly that.",
     "Sec. II-A",
     "Bold in the equations when it means the whole vector, plain with a "
     "subscript for one validator."),
    ("theta_i", "Theta sub i", "The share held by validator i.",
     "Subscript i indexes validators throughout.", "Sec. II-A", ""),
    ("phi", "Phi",
     "A second point of the simplex, compared against theta.",
     "Phi is the conventional partner to theta when a second parameter vector "
     "is needed.",
     "Eq. (4)", "Used for the nearest danger-region point in M_risk."),
    ("psi", "Psi", "Coordinates on the sphere, psi_i = 2 sqrt(theta_i).",
     "Psi is the usual label for a transformed coordinate system.",
     "Sec. III-B", ""),
    ("tau", "Tau", "A BFT threshold: 1/3, 1/2 or 2/3 of total stake.",
     "Tau is standard for a threshold or tolerance.", "Eq. (6)",
     "The paper evaluates 0.50 and 0.67 for N = 3, where 1/3 is degenerate."),
    ("sigma", "Sigma (lower case)",
     "The permutation that sorts stakes in decreasing order.",
     "Lower-case sigma is the standard notation for a permutation.",
     "Def. 1", "Distinct from capital Sigma, which is summation."),
    ("alpha", "Alpha",
     "Interpolation parameter from uniform to monopoly in the controlled "
     "centralisation experiment.",
     "Alpha is the usual name for an interpolation or mixing weight.",
     "Sec. VI-B", ""),
    ("eta", "Eta", "Learning rate of a governance update.",
     "Eta is the standard symbol for a step size in optimisation.",
     "Eq. (9)", ""),
    ("epsilon", "Epsilon",
     "Two uses: a vanishing stake in Proposition 1, and the 1e-4 regulariser "
     "that keeps R_eff finite.",
     "Epsilon is the conventional name for a small quantity.",
     "Prop. 1, Eq. (8)",
     "The two uses are unrelated; context separates them."),
    ("delta", "Delta (lower case)",
     "A perturbation size in Proposition 1.",
     "Lower-case delta is standard for a small change.", "Prop. 1", ""),
    ("delta_ij", "Kronecker delta",
     "One when i equals j, zero otherwise.",
     "The universal notation for the identity in index form; it is what makes "
     "the simplex FIM diagonal.",
     "Sec. III-A", ""),
    ("Delta", "Delta (capital)",
     "A finite change in a metric, as in the Gini and HHI columns of Table I.",
     "Capital delta is the standard prefix for a difference.", "Table I", ""),
    ("gamma", "Gamma", "A trajectory, or geodesic, on the staking manifold.",
     "Gamma is the standard name for a curve in differential geometry.",
     "Eq. (5)", "gamma' is its velocity."),
    ("rho", "Rho", "The Bhattacharyya coefficient, the overlap of two "
     "distributions.",
     "Rho is conventional for a correlation-like quantity on [0, 1].",
     "Sec. III-C", ""),
    ("pi", "Pi", "The constant, and the maximum Fisher-Rao distance.",
     "Two distributions with disjoint support are a quarter turn apart on the "
     "sphere, which is an arc of pi on the radius-2 sphere.",
     "Sec. III-C", "Used to normalise distances onto [0, 1]."),
    ("Sigma", "Sigma (capital)", "Summation.",
     "Universal mathematical notation.", "Eq. (1)", ""),
    ("nabla", "Nabla", "Gradient of the loss with respect to the parameters.",
     "Universal notation for a gradient.", "Eq. (9)", ""),
    ("nabla tilde", "Natural gradient",
     "The gradient preconditioned by the inverse Fisher metric.",
     "The tilde marks it as the natural counterpart of the ordinary gradient, "
     "which is the convention Amari introduced.",
     "Sec. IV-D", ""),
    ("partial", "Partial derivative", "Partial differentiation.",
     "Universal notation.", "Eq. (2)",
     "Also used for a set boundary, as in the boundary of C_tau."),

    "Latin letters, spaces and operators",
    ("N", "N", "Number of validators, or economic units after clustering.",
     "N is the standard symbol for a count of items.", "Sec. II-A", ""),
    ("i, j", "Indices", "Which validator is being referred to.",
     "Conventional index letters.", "Sec. II-A", ""),
    ("t", "t", "Time, measured in epochs.",
     "Conventional symbol for time.", "Sec. II-A", ""),
    ("k", "k", "The Nakamoto count: how many validators are needed.",
     "Conventional for a small integer count.", "Def. 1", ""),
    ("S_(N-1)", "Simplex",
     "The set of valid stake distributions, of dimension N-1.",
     "S for simplex. The subscript gives its dimension, which is one less "
     "than the number of validators because the shares must sum to one.",
     "Eq. (1)",
     "Printed as a plain capital S in this revision. Told apart from the "
     "sphere below by carrying a subscript rather than a superscript."),
    ("S^(N-1)", "Sphere",
     "The positive orthant of the sphere the simplex maps onto.",
     "S for sphere, superscript for its dimension, which is the standard "
     "convention in geometry.",
     "Thm. 1",
     "Also a plain capital S now. The sub/superscript distinction is the one "
     "carrying the meaning, so read the position of the index carefully."),
    ("R, R^N", "Real numbers, Euclidean space",
     "The ambient space the simplex is embedded in.",
     "R for the reals, superscript N for the number of dimensions.",
     "Sec. II-A",
     "Was a double-struck R; plain R in this revision."),
    ("C_tau", "Danger region",
     "The part of the simplex where some validator exceeds threshold tau.",
     "C for the critical, or coalition-controlled, region; the subscript names "
     "the threshold.",
     "Eq. (6)", "Was a script C; plain C in this revision."),
    ("boundary of C_tau", "Danger boundary",
     "The surface of the danger region, where a validator sits exactly at tau.",
     "The partial symbol is the standard notation for a set boundary.",
     "Eq. (7)", "This is the surface M_risk measures the distance to."),
    ("g_ij", "Metric tensor",
     "The Fisher Information Metric in index form.",
     "Lower-case g is the universal symbol for a Riemannian metric.",
     "Eq. (2)", ""),
    ("G", "Fisher matrix",
     "The same metric written as a matrix, so it can be inverted.",
     "Capital G is the matrix counterpart of g_ij.", "Eq. (10)",
     "G inverse equals diag(theta) on the simplex."),
    ("E", "Expectation",
     "Expected value, in the definition of the Fisher metric.",
     "E for expectation.", "Eq. (2)",
     "Was a double-struck E; plain E in this revision."),
    ("D_R", "Fisher-Rao distance",
     "Geodesic distance between two stake distributions.",
     "D for distance, subscript R for Rao, who introduced it.", "Eq. (4)", ""),
    ("M_risk", "Geodesic risk",
     "Fisher-Rao distance from the current state to the danger region.",
     "M for the metric of risk; the subscript says what it measures rather "
     "than indexing anything.",
     "Eq. (7)",
     "Was a script M; plain M in this revision. Appears as Mrisk in running "
     "text, matching how the original set it."),
    ("R_eff", "Effective scalar curvature",
     "Curvature proxy that diverges as validator behaviour becomes correlated.",
     "R is the standard symbol for scalar curvature; the subscript marks it as "
     "the effective value for interacting validators rather than the constant "
     "1/4 of the ideal simplex.",
     "Eq. (8)",
     "Distinct from R meaning the real numbers; the subscript disambiguates."),
    ("K", "Sectional curvature",
     "Curvature of a two-dimensional section, controlling shock response.",
     "K is the standard symbol for sectional or Gaussian curvature.",
     "Sec. III-D",
     "Positive K absorbs shocks, negative K amplifies them."),
    ("J", "Jacobi field",
     "The deviation between a trajectory and a nearby geodesic.",
     "J for Jacobi, after the equation that governs it.", "Eq. (5)", ""),
    ("Riem", "Riemann curvature tensor",
     "The full curvature of the manifold.",
     "Written out rather than abbreviated to avoid clashing with R.",
     "Eq. (5)", ""),
    ("L", "Governance loss",
     "The objective a governance controller minimises.",
     "L for loss.", "Eq. (9)",
     "Was a script L; plain L in this revision."),
    ("H", "Shannon entropy",
     "Dispersion of the stake distribution, in nats.",
     "H is Shannon's own notation for entropy.", "Sec. II-B", ""),
    ("c(t)", "Correlation proxy",
     "How concentrated the inflow of new stake is, on [0, 1).",
     "c for correlation. Written as a function of t because it is estimated "
     "afresh at each observation.",
     "Eq. (8)", "Section IV-F gives the estimator used on real data."),
    ("u", "Uniform distribution",
     "Equal shares for every validator, the maximum-entropy point.",
     "u for uniform.", "Sec. V-G",
     "The reference point most distances are measured to."),
    ("p(x; theta)", "Parametric model",
     "The probability of outcome x given parameters theta.",
     "Standard statistical notation; the semicolon separates data from "
     "parameters.",
     "Eq. (2)", "Here the categorical law of block proposer selection."),
    ("x_i, f_i", "Replicator state and fitness",
     "Share and fitness of strategy i in the evolutionary dynamics.",
     "Standard evolutionary game theory notation.", "Sec. V-F", ""),
    ("ds^2", "Line element",
     "Squared infinitesimal distance on the manifold.",
     "Universal notation in differential geometry.", "Eq. (3)", ""),
    ("tr(G)", "Trace",
     "Sum of the diagonal of the Fisher matrix.",
     "tr is the standard abbreviation for a matrix trace.", "Table III", ""),

    "A note on the notation in this revision",
    ("-", "Decorative letterforms removed",
     "Script and double-struck capitals were replaced by plain ones: script M, "
     "L, S and C, and double-struck R, E and S.",
     "The distinctions those typefaces carried are all still carried by "
     "position and subscript, so nothing became ambiguous, and plain capitals "
     "read as ordinary mathematics.",
     "Throughout",
     "The one pair worth watching is S with a subscript, the simplex, against "
     "S with a superscript, the sphere."),
    ("-", "Greek left as it was",
     "Theta, tau, phi, psi, sigma, alpha, eta, epsilon, delta, gamma, rho and "
     "pi are unchanged.",
     "Greek is ordinary mathematical notation, not decoration, and replacing "
     "it would have made the paper harder to read, not easier.",
     "Throughout", ""),
]


def main():
    print("Building reference workbooks")
    print("-" * 60)

    wb = Workbook()
    ws = wb.active
    ws.title = "Formulas"
    write_sheet(ws, F_HEADERS, F_WIDTHS, FORMULAS)
    n_f = sum(1 for r in FORMULAS if not isinstance(r, str))
    p1 = f"{OUT}/Formulas_Reference.xlsx"
    wb.save(p1)
    print(f"  {p1}: {n_f} formulas in "
          f"{sum(1 for r in FORMULAS if isinstance(r, str))} groups")

    wb2 = Workbook()
    ws2 = wb2.active
    ws2.title = "Symbols"
    write_sheet(ws2, S_HEADERS, S_WIDTHS, SYMBOLS)
    n_s = sum(1 for r in SYMBOLS if not isinstance(r, str))
    p2 = f"{OUT}/Symbols_Reference.xlsx"
    wb2.save(p2)
    print(f"  {p2}: {n_s} symbols in "
          f"{sum(1 for r in SYMBOLS if isinstance(r, str))} groups")
    print("-" * 60)


if __name__ == "__main__":
    main()
