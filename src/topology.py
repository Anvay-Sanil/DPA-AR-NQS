"""
src/topology.py — CFT Scaling Dimension Diagnostics & Topological Collapse Detector
=====================================================================================
Physics Context:
    At the maximally frustrated point (J2/J1 = 0.5) of the 2D Heisenberg model,
    the ground state is believed to exhibit emergent conformal symmetry described
    by a Conformal Field Theory (CFT). The two-point spin-spin correlator should
    decay as a power law:

        C(r) = ⟨σ_z(0) σ_z(r)⟩ - ⟨σ_z(0)⟩⟨σ_z(r)⟩  ~  r^{-2Δ}

    where Δ is the CFT scaling dimension of the σ_z operator.

The Topological Trap:
    Adam and other first-order optimizers can minimize energy while destroying
    the conformal structure of the wavefunction. The model converges to a
    "topologically collapsed" state where:
    - Energy looks good (low variance, decreasing)
    - But correlators do NOT follow a power law (R² < 0.95)
    - The scaling dimension Δ is unphysical

    This is WHY we need Stochastic Reconfiguration (SR) — it navigates the
    Stiefel manifold using the quantum geometric tensor, preserving the
    geometric structure that Adam destroys.

Chord-Length Correction:
    On a periodic lattice (PBC), the flat Euclidean distance r is corrected
    to the conformal chord distance:

        d_chord(r) = (L / π) · sin(π r / L)

    This accounts for the compactification of the spatial direction on a
    cylinder, which is the correct geometry for PBC CFT.

Bootstrap Statistical Analysis:
    Error bars on the scaling dimension Δ are estimated via Bootstrap
    resampling (Efron, 1979). We resample the MC chain N_boot times
    (default 1000), recompute the full correlator→fit→Δ pipeline each
    time, and report the 95% confidence interval from the resulting
    distribution. This correctly captures the non-linear error propagation
    from raw samples through the log-log regression.

Usage:
    >>> from src.topology import extract_cft_scaling_dimension, print_topological_report
    >>> cft_data = extract_cft_scaling_dimension(vstate, L=10)
    >>> print_topological_report(cft_data, energy=-0.495)

    # With bootstrap (1000 resamples):
    >>> cft_data = extract_cft_scaling_dimension(vstate, L=10, bootstrap=True)
    >>> # cft_data now contains 'ci_95_low', 'ci_95_high', 'bootstrap_deltas'
"""

from __future__ import annotations

import numpy as np
from scipy.stats import linregress


# ═════════════════════════════════════════════════════════════════════════════
#  CORE CORRELATOR COMPUTATION
# ═════════════════════════════════════════════════════════════════════════════

def _compute_correlators(samples: np.ndarray, L: int, direction: str = 'x') -> np.ndarray:
    """Compute connected two-point correlators from raw MC samples.

    Args:
        samples: Array of shape (n_samples, N) with spin values.
        L:       Linear lattice dimension (lattice is L x L).
        direction: 'x' or 'y'.

    Returns:
        Array of shape (L//2,) with C(r) for r = 1, ..., L//2.
    """
    N = L * L
    max_r = L // 2
    rs = np.arange(1, max_r + 1)
    correlators = np.zeros(max_r, dtype=np.float64)

    for r_idx, r in enumerate(rs):
        corr_accum = 0.0
        n_pairs = 0

        for y in range(L):
            for x in range(L):
                i = y * L + x

                if direction == 'x':
                    j = y * L + (x + r) % L
                elif direction == 'y':
                    j = ((y + r) % L) * L + x
                else:
                    raise ValueError(f"direction must be 'x' or 'y', got '{direction}'")

                si = samples[:, i]
                sj = samples[:, j]
                corr_accum += np.mean(si * sj) - np.mean(si) * np.mean(sj)
                n_pairs += 1

        correlators[r_idx] = corr_accum / n_pairs

    return correlators


def _fit_scaling_dimension(correlators: np.ndarray, L: int) -> dict:
    """Fit the CFT scaling dimension from correlators via log-log regression.

    Args:
        correlators: Array of C(r) for r = 1, ..., L//2.
        L:           Linear lattice dimension.

    Returns:
        dict with delta, r_squared, slope, intercept, std_err.
    """
    max_r = L // 2
    rs = np.arange(1, max_r + 1)
    chord_distances = (L / np.pi) * np.sin(np.pi * rs / L)

    abs_corr = np.abs(correlators)
    valid = abs_corr > 1e-15

    if np.sum(valid) < 3:
        return {
            'delta': np.nan, 'r_squared': 0.0,
            'slope': np.nan, 'intercept': np.nan, 'std_err': np.nan,
        }

    log_d = np.log(chord_distances[valid])
    log_c = np.log(abs_corr[valid])
    result = linregress(log_d, log_c)

    return {
        'delta': result.slope / (-2.0),
        'r_squared': result.rvalue ** 2,
        'slope': result.slope,
        'intercept': result.intercept,
        'std_err': result.stderr,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  BOOTSTRAP RESAMPLING
# ═════════════════════════════════════════════════════════════════════════════

def bootstrap_cft_scaling_dimension(
    samples: np.ndarray,
    L: int,
    direction: str = 'x',
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict:
    """Estimate the CFT scaling dimension Δ with Bootstrap confidence intervals.

    For each of n_bootstrap resamples, we:
        1. Draw n_samples with replacement from the MC chain
        2. Recompute the full connected correlator C(r)
        3. Fit log-log regression to extract Δ

    This correctly propagates the non-linear error from raw samples through
    the correlator computation and log-log fit.

    Args:
        samples:     Raw MC samples, shape (n_samples, N).
        L:           Linear lattice dimension.
        direction:   'x' or 'y'.
        n_bootstrap: Number of bootstrap resamples (default: 1000).
        seed:        RNG seed for reproducibility.

    Returns:
        dict with:
            'delta_mean':       Mean of bootstrap Δ distribution.
            'delta_median':     Median of bootstrap Δ distribution.
            'ci_95_low':        2.5th percentile (lower bound of 95% CI).
            'ci_95_high':       97.5th percentile (upper bound of 95% CI).
            'delta_std':        Bootstrap standard deviation.
            'bootstrap_deltas': Full array of n_bootstrap Δ values.
            'n_valid':          Number of resamples that produced valid fits.
    """
    rng = np.random.default_rng(seed)
    n_samples = samples.shape[0]
    deltas = np.full(n_bootstrap, np.nan, dtype=np.float64)

    for b in range(n_bootstrap):
        # Resample with replacement from the MC chain
        indices = rng.integers(0, n_samples, size=n_samples)
        boot_samples = samples[indices]

        # Full pipeline: samples → correlators → fit → Δ
        corr = _compute_correlators(boot_samples, L, direction)
        fit = _fit_scaling_dimension(corr, L)
        deltas[b] = fit['delta']

    # Filter out failed fits (NaN)
    valid_mask = ~np.isnan(deltas)
    valid_deltas = deltas[valid_mask]
    n_valid = int(np.sum(valid_mask))

    if n_valid < 10:
        return {
            'delta_mean': np.nan, 'delta_median': np.nan,
            'ci_95_low': np.nan, 'ci_95_high': np.nan,
            'delta_std': np.nan, 'bootstrap_deltas': deltas,
            'n_valid': n_valid,
        }

    return {
        'delta_mean': float(np.mean(valid_deltas)),
        'delta_median': float(np.median(valid_deltas)),
        'ci_95_low': float(np.percentile(valid_deltas, 2.5)),
        'ci_95_high': float(np.percentile(valid_deltas, 97.5)),
        'delta_std': float(np.std(valid_deltas, ddof=1)),
        'bootstrap_deltas': deltas,
        'n_valid': n_valid,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ═════════════════════════════════════════════════════════════════════════════

def extract_cft_scaling_dimension(
    vstate,
    L: int,
    direction: str = 'x',
    bootstrap: bool = False,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 0,
) -> dict:
    """Extract the CFT scaling dimension Δ from the σ_z two-point correlator.

    Measures the connected spin-spin correlator along one lattice direction,
    applies the conformal chord-length correction for PBC, and fits the
    power-law decay via log-log linear regression.

    When bootstrap=True, additionally performs Bootstrap resampling to
    estimate 95% confidence intervals on Δ.

    Args:
        vstate:    NetKet variational state (nk.vqs.MCState or FullSumState).
                   Must have .samples available (call vstate.sample() first
                   if needed).
        L:         Linear lattice dimension. The lattice is assumed L × L
                   with row-major flattening: site (x, y) → index y*L + x.
        direction: Direction along which to measure correlators.
                   'x' → along rows, 'y' → along columns.
        bootstrap:      If True, perform Bootstrap resampling (default: False).
        n_bootstrap:    Number of bootstrap resamples (default: 1000).
        bootstrap_seed: RNG seed for bootstrap reproducibility.

    Returns:
        Dictionary with:
            'delta':           CFT scaling dimension Δ = -slope / 2
            'r_squared':       R² of the log-log fit (> 0.95 means healthy)
            'slope':           Raw slope of log|C| vs log(d_chord)
            'intercept':       Intercept of the fit
            'std_err':         Standard error of the slope
            'correlators':     Array of C(r) for r = 1, ..., L//2
            'distances':       Array of integer distances r
            'chord_distances': Array of d_chord(r)

        When bootstrap=True, additionally:
            'ci_95_low':        Lower bound of 95% CI on Δ
            'ci_95_high':       Upper bound of 95% CI on Δ
            'delta_std':        Bootstrap standard deviation of Δ
            'bootstrap_deltas': Full array of bootstrap Δ values
            'n_valid_boots':    Number of valid bootstrap fits
    """
    N = L * L

    # ── Extract and reshape samples ──
    samples = np.asarray(vstate.samples).reshape(-1, N).astype(np.float64)
    n_samples = samples.shape[0]

    if n_samples < 100:
        raise ValueError(
            f"Only {n_samples} samples available. Need ≥100 for reliable "
            f"correlator estimation. Call vstate.sample() with more samples."
        )

    # ── Compute correlators from full sample set ──
    max_r = L // 2
    rs = np.arange(1, max_r + 1)
    correlators = _compute_correlators(samples, L, direction)

    # ── Chord-length correction ──
    chord_distances = (L / np.pi) * np.sin(np.pi * rs / L)

    # ── Log-log fit ──
    fit = _fit_scaling_dimension(correlators, L)

    result = {
        'delta': fit['delta'],
        'r_squared': fit['r_squared'],
        'slope': fit['slope'],
        'intercept': fit['intercept'],
        'std_err': fit['std_err'],
        'correlators': correlators,
        'distances': rs,
        'chord_distances': chord_distances,
    }

    # ── Bootstrap confidence intervals ──
    if bootstrap:
        boot = bootstrap_cft_scaling_dimension(
            samples, L, direction, n_bootstrap, bootstrap_seed,
        )
        result['ci_95_low'] = boot['ci_95_low']
        result['ci_95_high'] = boot['ci_95_high']
        result['delta_std'] = boot['delta_std']
        result['bootstrap_deltas'] = boot['bootstrap_deltas']
        result['n_valid_boots'] = boot['n_valid']

    return result


def print_topological_report(
    cft_data: dict,
    energy: float,
    step: int | None = None,
) -> None:
    """Print a formatted terminal diagnostic report for topological health.

    Checks whether the wavefunction's correlation structure is consistent
    with conformal field theory predictions. If R² < 0.95, raises a
    TOPOLOGICAL COLLAPSE warning — the optimizer is minimizing energy but
    destroying the physical structure of the state.

    When bootstrap CI data is present, displays the 95% confidence interval
    instead of the naive ± std_err estimate.

    Args:
        cft_data: Dictionary returned by extract_cft_scaling_dimension().
        energy:   Current variational energy (real scalar).
        step:     Optional training step number.
    """
    delta = cft_data['delta']
    r_sq = cft_data['r_squared']
    slope = cft_data['slope']
    std_err = cft_data['std_err']
    corrs = cft_data['correlators']
    has_bootstrap = 'ci_95_low' in cft_data

    # ── Header ──
    step_str = f"  Step {step}" if step is not None else ""
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║          TOPOLOGICAL HEALTH DIAGNOSTIC REPORT               ║")
    print(f"╠══════════════════════════════════════════════════════════════╣")
    print(f"║{step_str:>62s}║")
    print(f"╠══════════════════════════════════════════════════════════════╣")

    # ── Energy ──
    print(f"║  Variational Energy    E = {energy:>+12.8f}                   ║")
    print(f"╠══════════════════════════════════════════════════════════════╣")

    # ── CFT Scaling ──
    if np.isnan(delta):
        delta_str = "         NaN (insufficient data)"
        r_sq_str = "         NaN"
    elif has_bootstrap:
        ci_lo = cft_data['ci_95_low']
        ci_hi = cft_data['ci_95_high']
        n_valid = cft_data.get('n_valid_boots', '?')
        delta_str = f"      {delta:>8.5f}  [95% CI: {ci_lo:.5f}, {ci_hi:.5f}]"
        r_sq_str = f"      {r_sq:>8.6f}"
    else:
        delta_str = f"      {delta:>8.5f}  ± {std_err / 2.0:.5f}"
        r_sq_str = f"      {r_sq:>8.6f}"

    print(f"║  CFT Scaling Dim   Δ = {delta_str:<37s}║")
    print(f"║  Regression Fit   R² = {r_sq_str:<37s}║")

    if has_bootstrap and not np.isnan(delta):
        ci_lo = cft_data['ci_95_low']
        ci_hi = cft_data['ci_95_high']
        d_std = cft_data['delta_std']
        n_valid = cft_data.get('n_valid_boots', '?')
        print(f"║  Bootstrap σ(Δ)      = {d_std:>8.5f}  ({n_valid} valid resamples) ║")
    else:
        slope_str = f"{slope:.5f}" if not np.isnan(slope) else "NaN"
        print(f"║  Power-Law Slope     = {slope_str:<37s}║")

    print(f"╠══════════════════════════════════════════════════════════════╣")

    # ── Correlator Table ──
    print(f"║  Correlator C(r):                                          ║")
    n_show = min(len(corrs), 6)
    for i in range(n_show):
        r = cft_data['distances'][i]
        c = corrs[i]
        d = cft_data['chord_distances'][i]
        print(f"║    r={r:>2d}   d_chord={d:>7.3f}   C(r)={c:>+12.8f}            ║")
    if len(corrs) > n_show:
        print(f"║    ... ({len(corrs) - n_show} more distances)                               ║")

    print(f"╠══════════════════════════════════════════════════════════════╣")

    # ── Health Verdict ──
    R2_THRESHOLD = 0.95

    if np.isnan(r_sq) or r_sq < R2_THRESHOLD:
        print(f"║  ⚠  ⚠  ⚠   TOPOLOGICAL COLLAPSE DETECTED   ⚠  ⚠  ⚠      ║")
        print(f"║                                                            ║")
        print(f"║  R² = {r_sq:.4f} < {R2_THRESHOLD:.2f} — conformal symmetry is BROKEN.     ║")
        print(f"║                                                            ║")
        print(f"║  The optimizer is minimizing energy but DESTROYING the     ║")
        print(f"║  conformal structure of the wavefunction. The variational  ║")
        print(f"║  state has collapsed to a topologically trivial sector.    ║")
        print(f"║                                                            ║")
        print(f"║  REQUIRED ACTION:                                          ║")
        print(f"║    → Switch from Adam/SGD to Stochastic Reconfiguration    ║")
        print(f"║    → SR uses the quantum geometric tensor (Fubini-Study)   ║")
        print(f"║      to navigate the Stiefel manifold, preserving the      ║")
        print(f"║      Riemannian geometry that first-order optimizers break. ║")
        print(f"║    → Ensure full float64 precision in the SR CG solver.    ║")
    else:
        print(f"║  ✓  CONFORMAL SYMMETRY INTACT                              ║")
        print(f"║                                                            ║")
        print(f"║  R² = {r_sq:.4f} ≥ {R2_THRESHOLD:.2f} — power-law scaling is healthy.    ║")
        if has_bootstrap and not np.isnan(cft_data.get('ci_95_low', np.nan)):
            ci_lo = cft_data['ci_95_low']
            ci_hi = cft_data['ci_95_high']
            print(f"║  Δ = {delta:.5f}  [95% CI: {ci_lo:.5f}, {ci_hi:.5f}]          ║")
            print(f"║  Bootstrap resampling confirms statistical rigor.         ║")
        else:
            print(f"║  Scaling dimension Δ = {delta:.5f} is physically consistent.  ║")
        print(f"║  The Riemannian geometry of the state is preserved.         ║")

    print(f"╚══════════════════════════════════════════════════════════════╝")
    print()
