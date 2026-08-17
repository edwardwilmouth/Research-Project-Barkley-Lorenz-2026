# ============================================================
# run_new100_heldout.py
#
# New 100-seed held-out ray-wise diagnostic for SINDy-Lorenz
#
# Runs seeds 200,...,299.
# For each seed:
#   1. constructs coefficient ray Xi(lambda) = Xi0 + lambda d
#   2. scans lambda grid
#   3. saves full ray diagnostics
#   4. computes failure summaries for moving JS thresholds
#      tau_JS in {0.2, 0.3, 0.4, 0.5}
#   5. computes direction features and initial sensitivity features
#   6. compares new 100 seeds against old 200 / old 0-99 / old 100-199 if old CSV exists
#
# Recommended DCS use:
#   tmux new -s new100
#   python run_new100_heldout.py
#
# ============================================================

from pathlib import Path
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.spatial.distance import jensenshannon

try:
    import pysindy as ps
except ImportError as exc:
    raise ImportError(
        "This script needs PySINDy. Install it with:\n"
        "    pip install pysindy\n"
        "or load/install it in your DCS Python environment."
    ) from exc


# ============================================================
# 1. Settings
# ============================================================

# Core Lorenz settings
DT = 0.01
T_END = 1000.0
BURN_IN = 30.0
X0 = np.array([1.0, 1.0, 1.0])

SIGMA = 10.0
RHO = 28.0
BETA = 8.0 / 3.0

# Solver settings
RTOL = 1e-6
ATOL = 1e-8
MAX_STEP = 0.05
BLOWUP_RADIUS = 1e3

# This matches your notebook: DT_USED = DT / 5 = 0.002
DOWNSAMPLE_FACTOR = 5
DT_USED = DT / DOWNSAMPLE_FACTOR

# Failure settings
MIN_COVERAGE_FOR_VALID_RUN = 0.80
MIN_VALID_POST_BURN = 200
MIN_STD_Z = 1.0

# New held-out seeds
NEW_SEEDS = list(range(200, 300))

# Keep this the same as your 200-seed diagnostic unless you deliberately want finer
LAMBDA_GRID = np.linspace(0.0, 5.0, 101)

# Moving JS thresholds
JS_THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
PRIMARY_JS_THRESHOLD = 0.3

# Sensitivity finite-difference step
SENS_H = 1e-6

# Output folders
OUTDIR = Path("new100_heldout_outputs")
RAYDIR = OUTDIR / "raw_rays"
OUTDIR.mkdir(exist_ok=True)
RAYDIR.mkdir(exist_ok=True)

SUMMARY_ALL_TAU_PATH = OUTDIR / "new100_summary_all_tau.csv"
SUMMARY_TAU03_PATH = OUTDIR / "new100_summary_tau03.csv"
DIRECTION_FEATURES_PATH = OUTDIR / "new100_direction_features.csv"
SENSITIVITY_FEATURES_PATH = OUTDIR / "new100_sensitivity_features.csv"
DIRECTION_ANALYSIS_TAU03_PATH = OUTDIR / "new100_direction_analysis_tau03.csv"
THRESHOLD_SWEEP_PATH = OUTDIR / "new100_threshold_sweep_summary.csv"
COMPARISON_PATH = OUTDIR / "old_vs_new_comparison.csv"
ERROR_LOG_PATH = OUTDIR / "new100_error_log.csv"

OLD_PRIMARY_CSV_CANDIDATES = [
    "summary_200_ordered.csv",
    "direction_analysis_200.csv",
]

LABELS = ["x", "y", "z"]


# ============================================================
# 2. Lorenz data and baseline SINDy model
# ============================================================

def lorenz_rhs(t, state, sigma=SIGMA, rho=RHO, beta=BETA):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]


print("=" * 90)
print("Generating true Lorenz data and fitting baseline SINDy model")
print("=" * 90)

# Main grid for fitting SINDy
t = np.arange(0.0, T_END + DT, DT)

sol_true = solve_ivp(
    lorenz_rhs,
    (t[0], t[-1]),
    X0,
    t_eval=t,
    method="RK45",
    rtol=1e-8,
    atol=1e-10,
    max_step=MAX_STEP,
)

if not sol_true.success:
    raise RuntimeError(f"True Lorenz solve failed: {sol_true.message}")

X_true = sol_true.y.T

model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(degree=2),
    optimizer=ps.STLSQ(threshold=0.1),
)
model.fit(X_true, t=DT)

Xi = model.coefficients().copy()
powers = model.feature_library.powers_

print("Learned SINDy model:")
model.print()
print("Coefficient matrix shape:", Xi.shape)

# Higher-resolution grid used in ray diagnostics
t_used = np.arange(0.0, T_END + DT_USED, DT_USED)

sol_true_used = solve_ivp(
    lorenz_rhs,
    (t_used[0], t_used[-1]),
    X0,
    t_eval=t_used,
    method="RK45",
    rtol=1e-8,
    atol=1e-10,
    max_step=MAX_STEP,
)

if not sol_true_used.success:
    raise RuntimeError(f"True Lorenz solve on t_used failed: {sol_true_used.message}")

X_true_used = sol_true_used.y.T
burn_used = int(BURN_IN / DT_USED)
X_true_used_burn = X_true_used[burn_used:]

# Global histogram bins based on true Lorenz post-burn distribution
global_bin_edges = {}
for i, label in enumerate(LABELS):
    vals = X_true_used_burn[:, i]
    vmin, vmax = vals.min(), vals.max()
    pad = 0.05 * (vmax - vmin) if vmax > vmin else 1.0
    global_bin_edges[label] = np.linspace(vmin - pad, vmax + pad, 51)

print("Analysis grid length:", len(t_used))
print("Post-burn rows:", len(X_true_used_burn))


# ============================================================
# 3. Simulation and JS helpers
# ============================================================

def library_features(state, powers):
    state = np.asarray(state, dtype=float)
    feats = []
    for p in powers:
        val = 1.0
        for xj, pj in zip(state, p):
            if pj != 0:
                val *= xj ** pj
        feats.append(val)
    return np.array(feats, dtype=float)


def rhs_from_coefficients(Xi_matrix, powers):
    def rhs(ti, state):
        theta = library_features(state, powers)
        return theta @ Xi_matrix.T
    return rhs


def simulate_coeff_model(
    Xi_modified,
    x0,
    t_eval,
    powers,
    rtol=RTOL,
    atol=ATOL,
    max_step=MAX_STEP,
    blowup_radius=BLOWUP_RADIUS,
):
    """
    Simulate a coefficient-defined model.
    If the trajectory blows up or terminates early, return a NaN-padded array.
    """
    rhs = rhs_from_coefficients(Xi_modified, powers)

    def blowup_event(ti, yi):
        return blowup_radius - np.linalg.norm(yi)

    blowup_event.terminal = True
    blowup_event.direction = -1

    try:
        sol = solve_ivp(
            rhs,
            (t_eval[0], t_eval[-1]),
            x0,
            t_eval=t_eval,
            method="RK45",
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            events=blowup_event,
        )
    except Exception as exc:
        X_full = np.full((len(t_eval), len(x0)), np.nan)
        return X_full, True, f"exception: {type(exc).__name__}"

    X_full = np.full((len(t_eval), len(x0)), np.nan)
    if sol.y.ndim == 2 and sol.y.shape[1] > 0:
        X_full[: sol.y.shape[1], :] = sol.y.T

    if sol.success and sol.y.shape[1] == len(t_eval):
        return X_full, False, "ok"

    if sol.t_events is not None and len(sol.t_events) > 0 and len(sol.t_events[0]) > 0:
        return X_full, True, "blowup_event"

    if not sol.success:
        return X_full, True, f"solver_fail: {sol.message}"

    return X_full, True, "partial_output"


def js_distance(x_ref, x_model, bin_edges, eps=1e-12):
    x_ref = np.asarray(x_ref, dtype=float)
    x_model = np.asarray(x_model, dtype=float)

    x_ref = x_ref[np.isfinite(x_ref)]
    x_model = x_model[np.isfinite(x_model)]

    if len(x_ref) < 2 or len(x_model) < 2:
        return np.nan

    p, _ = np.histogram(x_ref, bins=bin_edges, density=False)
    q, _ = np.histogram(x_model, bins=bin_edges, density=False)

    p = p.astype(float) + eps
    q = q.astype(float) + eps

    p /= p.sum()
    q /= q.sum()

    return float(jensenshannon(p, q))


# Quick baseline check
X_sindy_used, baseline_failed, baseline_status = simulate_coeff_model(
    Xi,
    X_true_used[0],
    t_used,
    powers,
)
print("Baseline learned-model status:", baseline_status)


# ============================================================
# 4. Coefficient/equilibrium/stability helpers
# ============================================================

def get_effective_coeffs(Xi_matrix, powers):
    """
    Extract coefficients for:
        xdot = a_x*x + b_x*y
        ydot = a_y*x + b_y*y + c_y*x*z
        zdot = a_z*z + b_z*x*y
    """
    power_to_idx = {tuple(map(int, p)): j for j, p in enumerate(powers)}

    def coeff(eq_row, power_tuple):
        j = power_to_idx.get(tuple(power_tuple), None)
        if j is None:
            return 0.0
        return float(Xi_matrix[eq_row, j])

    return {
        "a_x": coeff(0, (1, 0, 0)),
        "b_x": coeff(0, (0, 1, 0)),
        "a_y": coeff(1, (1, 0, 0)),
        "b_y": coeff(1, (0, 1, 0)),
        "c_y": coeff(1, (1, 0, 1)),
        "a_z": coeff(2, (0, 0, 1)),
        "b_z": coeff(2, (1, 1, 0)),
    }


def nonzero_equilibrium_condition(coefs, tol=1e-12):
    """
    Computes k, z_star and x_*^2 for nonzero equilibria.
    Nonzero equilibria exist iff x_*^2 > 0.
    """
    a_x = coefs["a_x"]
    b_x = coefs["b_x"]
    a_y = coefs["a_y"]
    b_y = coefs["b_y"]
    c_y = coefs["c_y"]
    a_z = coefs["a_z"]
    b_z = coefs["b_z"]

    if abs(b_x) < tol or abs(c_y) < tol or abs(a_z) < tol or abs(b_z) < tol:
        return {
            "k": np.nan,
            "z_star_formula": np.nan,
            "x2_nonzero": np.nan,
            "nonzero_pair_exists": False,
            "degenerate": True,
        }

    k = -a_x / b_x
    z_star = -(a_y + b_y * k) / c_y
    denom = -(b_z / a_z) * k

    if abs(denom) < tol:
        return {
            "k": float(k),
            "z_star_formula": float(z_star),
            "x2_nonzero": np.nan,
            "nonzero_pair_exists": False,
            "degenerate": True,
        }

    x2 = z_star / denom

    return {
        "k": float(k),
        "z_star_formula": float(z_star),
        "x2_nonzero": float(x2),
        "nonzero_pair_exists": bool(x2 > tol),
        "degenerate": False,
    }


def deduplicate_equilibria(eqs, tol=1e-9):
    out = []
    for e in eqs:
        if not any(np.linalg.norm(e - f) < tol for f in out):
            out.append(e)
    return out


def equilibria_from_coeffs(coefs, tol=1e-12):
    """
    Analytically solve equilibria for the Lorenz-type learned model.
    Returns origin plus nonzero pair if real.
    """
    eqs = [np.array([0.0, 0.0, 0.0], dtype=float)]

    cond = nonzero_equilibrium_condition(coefs, tol=tol)

    if not cond["nonzero_pair_exists"]:
        return deduplicate_equilibria(eqs)

    k = cond["k"]
    z_star = cond["z_star_formula"]
    x2 = cond["x2_nonzero"]

    x_star = np.sqrt(x2)
    y_star = k * x_star

    eqs.append(np.array([x_star, y_star, z_star], dtype=float))
    eqs.append(np.array([-x_star, -y_star, z_star], dtype=float))

    return deduplicate_equilibria(eqs)


def jacobian_from_coeffs(state, coefs):
    x, y, z = map(float, state)

    a_x = coefs["a_x"]
    b_x = coefs["b_x"]
    a_y = coefs["a_y"]
    b_y = coefs["b_y"]
    c_y = coefs["c_y"]
    a_z = coefs["a_z"]
    b_z = coefs["b_z"]

    return np.array(
        [
            [a_x, b_x, 0.0],
            [a_y + c_y * z, b_y, c_y * x],
            [b_z * y, b_z * x, a_z],
        ],
        dtype=float,
    )


def stability_diagnostics(coefs, tol=1e-8):
    """Compute stability information for origin and nonzero equilibria."""
    eqs = equilibria_from_coeffs(coefs)

    origin_stable = False
    origin_max_real = np.nan

    stable_nonzero_exists = False
    min_nonzero_max_real = np.nan
    nonzero_count = 0

    for eq in eqs:
        J = jacobian_from_coeffs(eq, coefs)
        eigs = np.linalg.eigvals(J)
        max_real = float(np.max(np.real(eigs)))

        is_origin = np.linalg.norm(eq) < 1e-8
        is_stable = max_real < -tol

        if is_origin:
            origin_max_real = max_real
            origin_stable = is_stable
        else:
            nonzero_count += 1
            if np.isnan(min_nonzero_max_real):
                min_nonzero_max_real = max_real
            else:
                min_nonzero_max_real = min(min_nonzero_max_real, max_real)

            if is_stable:
                stable_nonzero_exists = True

    return {
        "num_equilibria": int(len(eqs)),
        "origin_max_real": float(origin_max_real),
        "origin_stable": bool(origin_stable),
        "stable_nonzero_exists": bool(stable_nonzero_exists),
        "nonzero_count": int(nonzero_count),
        "min_nonzero_max_real": (
            float(min_nonzero_max_real)
            if np.isfinite(min_nonzero_max_real)
            else np.nan
        ),
    }


# ============================================================
# 5. Ray construction
# ============================================================

def direction_from_seed(Xi, seed, tol=1e-12):
    """
    Multiplicative perturbation direction:
        Xi_ij(lambda) = Xi_ij * (1 + lambda Z_ij)
    so:
        d_ij = Xi_ij Z_ij
    on nonzero support.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(Xi.shape)

    d = np.zeros_like(Xi)
    mask = np.abs(Xi) > tol
    d[mask] = Xi[mask] * Z[mask]

    return d


def Xi_on_ray(Xi, d, lam):
    return Xi + lam * d


# ============================================================
# 6. Direction and sensitivity features
# ============================================================

def direction_features(Xi, seed, powers):
    d = direction_from_seed(Xi, seed)

    features = {
        "seed": int(seed),
        "d_norm": float(np.linalg.norm(d)),
        "d_max_abs": float(np.max(np.abs(d))),
    }

    d_coefs = get_effective_coeffs(d, powers)

    for key, value in d_coefs.items():
        features[f"d_{key}"] = float(value)

    return features


def alpha_nonzero_from_Xi(Xi_matrix, powers):
    coefs = get_effective_coeffs(Xi_matrix, powers)
    stab = stability_diagnostics(coefs)
    return stab["min_nonzero_max_real"]


def sensitivity_features(Xi, seed, powers, h=SENS_H):
    """
    Direction-only finite-difference sensitivities at lambda=0.

    Returns:
        k'(0), z_*'(0), (x_*^2)'(0), alpha_nonzero'(0)

    These are deterministic functions of d for the fixed baseline Xi.
    """
    d = direction_from_seed(Xi, seed)

    Xi0 = Xi_on_ray(Xi, d, 0.0)
    Xih = Xi_on_ray(Xi, d, h)

    coefs0 = get_effective_coeffs(Xi0, powers)
    coefsh = get_effective_coeffs(Xih, powers)

    cond0 = nonzero_equilibrium_condition(coefs0)
    condh = nonzero_equilibrium_condition(coefsh)

    alpha0 = alpha_nonzero_from_Xi(Xi0, powers)
    alphah = alpha_nonzero_from_Xi(Xih, powers)

    def fd(vh, v0):
        if not np.isfinite(vh) or not np.isfinite(v0):
            return np.nan
        return float((vh - v0) / h)

    out = {
        "seed": int(seed),
        "k0": cond0["k"],
        "z_star0": cond0["z_star_formula"],
        "x2_nonzero0": cond0["x2_nonzero"],
        "alpha_nonzero0": alpha0,
        "k_prime0": fd(condh["k"], cond0["k"]),
        "z_star_prime0": fd(condh["z_star_formula"], cond0["z_star_formula"]),
        "x2_nonzero_prime0": fd(condh["x2_nonzero"], cond0["x2_nonzero"]),
        "alpha_nonzero_prime0": fd(alphah, alpha0),
    }

    return out


# ============================================================
# 7. One-point and one-ray diagnostics
# ============================================================

def analyse_ray_point(seed, lam, Xi, d, powers, t_eval, X_true_eval, burn_index):
    Xi_lam = Xi_on_ray(Xi, d, lam)

    Xp, failed_early, status = simulate_coeff_model(
        Xi_lam,
        X_true_eval[0],
        t_eval,
        powers,
    )

    Xp_burn = Xp[burn_index:]
    Xtrue_burn = X_true_eval[burn_index:]

    finite_rows = np.all(np.isfinite(Xp_burn), axis=1)
    coverage = finite_rows.sum() / len(finite_rows) if len(finite_rows) else 0.0

    js_vals = {}
    std_vals = {}
    mean_vals = {}

    for i, label in enumerate(LABELS):
        pert_sig = Xp_burn[:, i]
        ref_sig = Xtrue_burn[:, i]

        js_vals[f"{label}_js"] = js_distance(
            ref_sig,
            pert_sig,
            global_bin_edges[label],
        )

        finite_sig = pert_sig[np.isfinite(pert_sig)]
        if len(finite_sig) > 0:
            std_vals[f"{label}_std"] = float(np.std(finite_sig))
            mean_vals[f"{label}_mean"] = float(np.mean(finite_sig))
        else:
            std_vals[f"{label}_std"] = np.nan
            mean_vals[f"{label}_mean"] = np.nan

    js_array = np.array([js_vals["x_js"], js_vals["y_js"], js_vals["z_js"]], dtype=float)
    if np.all(~np.isfinite(js_array)):
        max_js = np.nan
    else:
        max_js = float(np.nanmax(js_array))

    coefs = get_effective_coeffs(Xi_lam, powers)
    eq_condition = nonzero_equilibrium_condition(coefs)
    stab = stability_diagnostics(coefs)

    return {
        "seed": int(seed),
        "lambda": float(lam),
        "failed_early": bool(failed_early),
        "status": status,
        "coverage": float(coverage),
        "max_js": max_js,
        **js_vals,
        **std_vals,
        **mean_vals,
        **coefs,
        **eq_condition,
        **stab,
    }


def analyse_direction(seed, lambda_grid, Xi, powers, t_eval, X_true_eval, burn_index, progress_every=None):
    d = direction_from_seed(Xi, seed)

    rows = []
    for k, lam in enumerate(lambda_grid, 1):
        if progress_every is not None and k % progress_every == 0:
            print(f"seed={seed}: {k}/{len(lambda_grid)} lambda={lam:.4f}", flush=True)

        rows.append(
            analyse_ray_point(
                seed=seed,
                lam=lam,
                Xi=Xi,
                d=d,
                powers=powers,
                t_eval=t_eval,
                X_true_eval=X_true_eval,
                burn_index=burn_index,
            )
        )

    return pd.DataFrame(rows)


# ============================================================
# 8. Failure threshold extraction
# ============================================================

def first_lambda_where(df, condition_col):
    rows = df[df[condition_col]]
    if len(rows) == 0:
        return np.nan
    return float(rows.sort_values("lambda")["lambda"].iloc[0])


def extract_failure_thresholds(ray_df, js_threshold=0.3, min_coverage=0.8, min_std_z=1.0):
    df = ray_df.sort_values("lambda").reset_index(drop=True).copy()

    df["stat_failure"] = df["max_js"] > js_threshold
    df["blowup_failure"] = df["failed_early"] | (df["coverage"] < min_coverage)
    df["z_collapse_failure"] = df["z_std"] < min_std_z
    df["struct_failure"] = ~df["nonzero_pair_exists"]
    df["stable_nonzero_failure"] = df["stable_nonzero_exists"]
    df["origin_failure"] = df["origin_stable"]

    thresholds = {
        "lambda_stat": first_lambda_where(df, "stat_failure"),
        "lambda_blowup": first_lambda_where(df, "blowup_failure"),
        "lambda_z_collapse": first_lambda_where(df, "z_collapse_failure"),
        "lambda_struct": first_lambda_where(df, "struct_failure"),
        "lambda_stable_nonzero": first_lambda_where(df, "stable_nonzero_failure"),
        "lambda_origin": first_lambda_where(df, "origin_failure"),
    }

    return thresholds, df


def classify_failure_mechanism(thresholds, tie_tol=1e-10):
    """
    If several thresholds occur at same first lambda, report tied mechanisms,
    but choose the primary label using a dynamical-priority order.
    """
    candidates = {
        "lambda_blowup": (
            thresholds["lambda_blowup"],
            "blow-up / invalid dynamics",
        ),
        "lambda_stable_nonzero": (
            thresholds["lambda_stable_nonzero"],
            "stable nonzero fixed-point collapse",
        ),
        "lambda_origin": (
            thresholds["lambda_origin"],
            "stable origin collapse",
        ),
        "lambda_struct": (
            thresholds["lambda_struct"],
            "loss of nonzero equilibrium pair",
        ),
        "lambda_z_collapse": (
            thresholds["lambda_z_collapse"],
            "variance collapse",
        ),
        "lambda_stat": (
            thresholds["lambda_stat"],
            "statistical / attractor reorganisation",
        ),
    }

    finite_candidates = {
        key: (lam, label)
        for key, (lam, label) in candidates.items()
        if np.isfinite(lam)
    }

    if len(finite_candidates) == 0:
        return {
            "lambda_fail": np.nan,
            "failure_mechanism": "no detected failure",
            "tied_failure_mechanisms": "",
            "num_tied_mechanisms": 0,
        }

    lambda_fail = min(lam for lam, _ in finite_candidates.values())

    tied = {
        key: label
        for key, (lam, label) in finite_candidates.items()
        if abs(lam - lambda_fail) <= tie_tol
    }

    priority = [
        "lambda_blowup",
        "lambda_stable_nonzero",
        "lambda_origin",
        "lambda_struct",
        "lambda_z_collapse",
        "lambda_stat",
    ]

    primary_key = next(key for key in priority if key in tied)
    primary_label = tied[primary_key]

    return {
        "lambda_fail": float(lambda_fail),
        "failure_mechanism": primary_label,
        "tied_failure_mechanisms": " + ".join(tied[key] for key in priority if key in tied),
        "num_tied_mechanisms": len(tied),
    }


def summarise_direction(ray_df, js_threshold=0.3, min_coverage=0.8, min_std_z=1.0):
    thresholds, labelled_df = extract_failure_thresholds(
        ray_df,
        js_threshold=js_threshold,
        min_coverage=min_coverage,
        min_std_z=min_std_z,
    )

    classification = classify_failure_mechanism(thresholds)

    summary = {
        "seed": int(ray_df["seed"].iloc[0]),
        **thresholds,
        **classification,
    }

    return summary, labelled_df


def add_threshold_order_columns(summary_df):
    df = summary_df.copy()

    def lt(a, b):
        return np.isfinite(a) and np.isfinite(b) and a < b

    def eq(a, b, tol=1e-10):
        return np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol

    df["stat_before_struct"] = [
        lt(a, b) for a, b in zip(df["lambda_stat"], df["lambda_struct"])
    ]

    df["stat_equals_stable_nonzero"] = [
        eq(a, b) for a, b in zip(df["lambda_stat"], df["lambda_stable_nonzero"])
    ]

    df["stable_nonzero_before_struct"] = [
        lt(a, b) for a, b in zip(df["lambda_stable_nonzero"], df["lambda_struct"])
    ]

    df["origin_before_struct"] = [
        lt(a, b) for a, b in zip(df["lambda_origin"], df["lambda_struct"])
    ]

    df["blowup_equals_struct"] = [
        eq(a, b) for a, b in zip(df["lambda_blowup"], df["lambda_struct"])
    ]

    return df


# ============================================================
# 9. Moving JS threshold helpers
# ============================================================

def summarise_one_ray_all_thresholds(ray_df, seed):
    rows = []

    for tau in JS_THRESHOLDS:
        summary, _ = summarise_direction(
            ray_df,
            js_threshold=tau,
            min_coverage=MIN_COVERAGE_FOR_VALID_RUN,
            min_std_z=MIN_STD_Z,
        )

        summary = dict(summary)
        summary["seed"] = int(seed)
        summary["tau_js"] = float(tau)
        rows.append(summary)

    return rows


def make_threshold_sweep_table(all_tau_df):
    rows = []

    for tau, g in all_tau_df.groupby("tau_js"):
        row = {
            "tau_js": float(tau),
            "n": int(len(g)),
        }

        if "stat_before_struct" in g.columns:
            row["stat_before_struct_count"] = int(g["stat_before_struct"].sum())
            row["stat_before_struct_fraction"] = float(g["stat_before_struct"].mean())

        if "failure_mechanism" in g.columns:
            counts = g["failure_mechanism"].value_counts()
            for mech, count in counts.items():
                clean = (
                    str(mech)
                    .replace(" ", "_")
                    .replace("/", "_")
                    .replace("-", "_")
                    .replace("__", "_")
                )
                row[f"count_{clean}"] = int(count)

        rows.append(row)

    return pd.DataFrame(rows).sort_values("tau_js")


def find_old_csv():
    for p in OLD_PRIMARY_CSV_CANDIDATES:
        if Path(p).exists():
            return Path(p)
    return None


def summarise_population(name, df):
    df = add_threshold_order_columns(df)

    row = {
        "group": name,
        "n": int(len(df)),
    }

    if "stat_before_struct" in df.columns:
        row["stat_before_struct_count"] = int(df["stat_before_struct"].sum())
        row["stat_before_struct_fraction"] = float(df["stat_before_struct"].mean())

    if "failure_mechanism" in df.columns:
        counts = df["failure_mechanism"].value_counts()
        for mech, count in counts.items():
            clean = (
                str(mech)
                .replace(" ", "_")
                .replace("/", "_")
                .replace("-", "_")
                .replace("__", "_")
            )
            row[f"count_{clean}"] = int(count)

    return row


def compare_old_new(new_tau03_df):
    rows = []

    rows.append(summarise_population("new_200_299_tau03", new_tau03_df))

    old_path = find_old_csv()

    if old_path is not None:
        old_df = pd.read_csv(old_path)

        # If old file has tau_js from a threshold sweep, use tau=0.3 only.
        if "tau_js" in old_df.columns:
            old_df = old_df[np.isclose(old_df["tau_js"], PRIMARY_JS_THRESHOLD)].copy()

        rows.append(summarise_population(f"old_from_{old_path.name}", old_df))

        if "seed" in old_df.columns:
            old_0_99 = old_df[(old_df["seed"] >= 0) & (old_df["seed"] <= 99)].copy()
            old_100_199 = old_df[(old_df["seed"] >= 100) & (old_df["seed"] <= 199)].copy()

            if len(old_0_99) > 0:
                rows.append(summarise_population("old_0_99", old_0_99))

            if len(old_100_199) > 0:
                rows.append(summarise_population("old_100_199", old_100_199))

    return pd.DataFrame(rows)


# ============================================================
# 10. Checkpoint helpers
# ============================================================

def load_existing_if_any():
    summary_rows = []
    direction_feature_rows = []
    sensitivity_feature_rows = []
    error_rows = []

    completed_seeds = set()

    if SUMMARY_TAU03_PATH.exists() and SUMMARY_ALL_TAU_PATH.exists():
        existing_tau03 = pd.read_csv(SUMMARY_TAU03_PATH)
        existing_all = pd.read_csv(SUMMARY_ALL_TAU_PATH)

        if "seed" in existing_tau03.columns:
            completed_seeds = set(existing_tau03["seed"].astype(int).tolist())

        summary_rows = existing_all.to_dict("records")

        print(f"Resuming: found {len(completed_seeds)} completed seeds.")

    if DIRECTION_FEATURES_PATH.exists():
        direction_feature_rows = pd.read_csv(DIRECTION_FEATURES_PATH).to_dict("records")

    if SENSITIVITY_FEATURES_PATH.exists():
        sensitivity_feature_rows = pd.read_csv(SENSITIVITY_FEATURES_PATH).to_dict("records")

    if ERROR_LOG_PATH.exists():
        error_rows = pd.read_csv(ERROR_LOG_PATH).to_dict("records")

    return completed_seeds, summary_rows, direction_feature_rows, sensitivity_feature_rows, error_rows


def save_checkpoint(summary_rows, direction_feature_rows, sensitivity_feature_rows, error_rows):
    if summary_rows:
        all_tau_df = pd.DataFrame(summary_rows)
        all_tau_df = add_threshold_order_columns(all_tau_df)
        all_tau_df.to_csv(SUMMARY_ALL_TAU_PATH, index=False)

        tau03_df = all_tau_df[np.isclose(all_tau_df["tau_js"], PRIMARY_JS_THRESHOLD)].copy()
        tau03_df.to_csv(SUMMARY_TAU03_PATH, index=False)

    if direction_feature_rows:
        pd.DataFrame(direction_feature_rows).to_csv(DIRECTION_FEATURES_PATH, index=False)

    if sensitivity_feature_rows:
        pd.DataFrame(sensitivity_feature_rows).to_csv(SENSITIVITY_FEATURES_PATH, index=False)

    if error_rows:
        pd.DataFrame(error_rows).to_csv(ERROR_LOG_PATH, index=False)


# ============================================================
# 11. Main run
# ============================================================

def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    completed_seeds, summary_rows, direction_feature_rows, sensitivity_feature_rows, error_rows = (
        load_existing_if_any()
    )

    for idx, seed in enumerate(NEW_SEEDS, start=1):
        if seed in completed_seeds:
            print(f"Skipping seed {seed}; already completed.", flush=True)
            continue

        print("=" * 90, flush=True)
        print(f"Running new held-out seed {seed} ({idx}/{len(NEW_SEEDS)})", flush=True)
        start = time.time()

        try:
            ray_df = analyse_direction(
                seed=seed,
                lambda_grid=LAMBDA_GRID,
                Xi=Xi,
                powers=powers,
                t_eval=t_used,
                X_true_eval=X_true_used,
                burn_index=burn_used,
                progress_every=None,
            )

            # Save full ray diagnostics for this seed.
            ray_path = RAYDIR / f"ray_seed_{seed}.csv.gz"
            ray_df.to_csv(ray_path, index=False, compression="gzip")

            # Summarise this same ray under all moving JS thresholds.
            seed_summary_rows = summarise_one_ray_all_thresholds(ray_df, seed)
            summary_rows.extend(seed_summary_rows)

            # Add raw direction features.
            direction_feature_rows.append(direction_features(Xi, seed, powers))

            # Add initial sensitivity features.
            sensitivity_feature_rows.append(sensitivity_features(Xi, seed, powers))

            elapsed = time.time() - start
            print(f"Finished seed {seed} in {elapsed / 60:.2f} minutes.", flush=True)
            print(f"Saved raw ray to {ray_path}", flush=True)

        except Exception as exc:
            elapsed = time.time() - start
            print(f"ERROR on seed {seed} after {elapsed / 60:.2f} minutes.", flush=True)
            print(repr(exc), flush=True)

            error_rows.append(
                {
                    "seed": int(seed),
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "elapsed_seconds": float(elapsed),
                }
            )

        # Save after every seed.
        save_checkpoint(
            summary_rows,
            direction_feature_rows,
            sensitivity_feature_rows,
            error_rows,
        )
        print("Checkpoint saved.", flush=True)

    # Final outputs
    all_tau_df = pd.DataFrame(summary_rows)
    all_tau_df = add_threshold_order_columns(all_tau_df)
    all_tau_df.to_csv(SUMMARY_ALL_TAU_PATH, index=False)

    tau03_df = all_tau_df[np.isclose(all_tau_df["tau_js"], PRIMARY_JS_THRESHOLD)].copy()
    tau03_df.to_csv(SUMMARY_TAU03_PATH, index=False)

    direction_features_df = pd.DataFrame(direction_feature_rows).drop_duplicates("seed")
    sensitivity_features_df = pd.DataFrame(sensitivity_feature_rows).drop_duplicates("seed")

    direction_features_df.to_csv(DIRECTION_FEATURES_PATH, index=False)
    sensitivity_features_df.to_csv(SENSITIVITY_FEATURES_PATH, index=False)

    # Merge tau=0.3 summaries with direction and sensitivity features.
    direction_analysis_tau03 = (
        tau03_df
        .merge(direction_features_df, on="seed", how="left")
        .merge(sensitivity_features_df, on="seed", how="left")
    )
    direction_analysis_tau03.to_csv(DIRECTION_ANALYSIS_TAU03_PATH, index=False)

    # Moving-threshold summary.
    threshold_sweep = make_threshold_sweep_table(all_tau_df)
    threshold_sweep.to_csv(THRESHOLD_SWEEP_PATH, index=False)

    # Old vs new comparison.
    comparison = compare_old_new(tau03_df)
    comparison.to_csv(COMPARISON_PATH, index=False)

    print("\n" + "=" * 90)
    print("NEW 100-SEED HELD-OUT RUN COMPLETE")
    print("=" * 90)

    print("\nPrimary tau=0.3 mechanism counts:")
    if "failure_mechanism" in tau03_df.columns:
        print(tau03_df["failure_mechanism"].value_counts())

    print("\nThreshold sweep summary:")
    print(threshold_sweep)

    print("\nOld vs new comparison:")
    print(comparison)

    print("\nSaved files:")
    print(f"  {SUMMARY_ALL_TAU_PATH}")
    print(f"  {SUMMARY_TAU03_PATH}")
    print(f"  {DIRECTION_FEATURES_PATH}")
    print(f"  {SENSITIVITY_FEATURES_PATH}")
    print(f"  {DIRECTION_ANALYSIS_TAU03_PATH}")
    print(f"  {THRESHOLD_SWEEP_PATH}")
    print(f"  {COMPARISON_PATH}")
    print(f"  Raw rays in: {RAYDIR}")

    if error_rows:
        print(f"  Errors in: {ERROR_LOG_PATH}")


if __name__ == "__main__":
    main()
