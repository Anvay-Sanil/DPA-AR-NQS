#!/usr/bin/env python3
"""
scripts/generate_gallery.py — Publication-Quality Diagnostic Gallery Generator
================================================================================
Generates high-resolution SVG/PNG plots from real training data for the
DPA-AR-NQS project's docs/gallery/ directory.

Plots:
    1. Chord-Length Correlation Decay — C(r) vs d_chord(r) on log-log scales
       with fitted power law and 95% Bootstrap CI band.
    2. Energy Variance Stability — σ²/E² vs training step, proving SR optimizer
       stability with moving-average smoothing.

Data Source:
    Reads from training_log.jsonl produced by main_training.py.
    WILL NOT generate synthetic data by default. If no log is found, the script
    fails with an explicit error directing the user to train first.

    The --demo flag generates plots from synthetic data for UI/formatting checks
    ONLY, with a massive warning banner.

Usage:
    python scripts/generate_gallery.py --log results/L6/training_log.jsonl
    python scripts/generate_gallery.py --demo    # WARNING: synthetic data
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, AutoMinorLocator


# ═════════════════════════════════════════════════════════════════════════════
#  STYLE CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

STYLE = {
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman', 'DejaVu Serif', 'Times New Roman'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'axes.titleweight': 'bold',
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'lines.linewidth': 1.8,
}


# ═════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_training_log(path: Path) -> list[dict]:
    """Load a JSONL training log file."""
    records = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def generate_synthetic_data() -> tuple[list[dict], dict]:
    """Generate synthetic training data for --demo mode ONLY.

    Returns:
        (training_records, correlator_data)
    """
    rng = np.random.default_rng(42)
    n_steps = 500
    records = []

    # Simulate energy convergence with noise
    e_final = -0.4945
    for i in range(n_steps):
        t = i / n_steps
        # Exponential decay toward ground state
        e = e_final + 0.3 * np.exp(-5 * t) + 0.002 * rng.standard_normal()
        var = 0.1 * np.exp(-3 * t) + 0.001 + 0.0005 * rng.standard_normal()
        var = max(var, 1e-5)
        records.append({
            'step': i * 10,
            'energy_mean': float(e),
            'energy_variance': float(var),
            'energy_error': float(np.sqrt(var / 4096)),
        })

    # Simulate correlator data (power law decay with noise)
    L = 10
    rs = np.arange(1, L // 2 + 1)
    chord = (L / np.pi) * np.sin(np.pi * rs / L)
    delta_true = 0.125
    corr = 0.5 * chord ** (-2 * delta_true) * (1 + 0.05 * rng.standard_normal(len(rs)))

    boot_deltas = delta_true + 0.008 * rng.standard_normal(1000)

    corr_data = {
        'correlators': corr,
        'distances': rs,
        'chord_distances': chord,
        'delta': delta_true,
        'r_squared': 0.987,
        'slope': -2 * delta_true,
        'intercept': np.log(0.5),
        'ci_95_low': float(np.percentile(boot_deltas, 2.5)),
        'ci_95_high': float(np.percentile(boot_deltas, 97.5)),
        'bootstrap_deltas': boot_deltas,
    }

    return records, corr_data


# ═════════════════════════════════════════════════════════════════════════════
#  PLOT 1: CORRELATION DECAY
# ═════════════════════════════════════════════════════════════════════════════

def plot_correlation_decay(cft_data: dict, output_dir: Path, is_demo: bool = False):
    """Generate log-log plot of |C(r)| vs d_chord(r) with power law fit."""
    plt.rcParams.update(STYLE)

    fig, ax = plt.subplots(figsize=(8, 6))

    chord = cft_data['chord_distances']
    corr = np.abs(cft_data['correlators'])
    delta = cft_data['delta']
    r_sq = cft_data['r_squared']

    # Data points
    ax.scatter(chord, corr, s=80, c='#E91E63', edgecolors='#880E4F',
               linewidths=1.2, zorder=5, label=r'$|C(r)|$ (measured)')

    # Fitted power law
    d_fit = np.linspace(chord.min() * 0.8, chord.max() * 1.2, 200)
    A = np.exp(cft_data['intercept'])
    c_fit = A * d_fit ** cft_data['slope']
    ax.plot(d_fit, c_fit, color='#2196F3', lw=2.0, ls='--', zorder=4,
            label=rf'Fit: $\Delta = {delta:.4f}$ ($R^2 = {r_sq:.4f}$)')

    # Bootstrap CI band (if available)
    if 'bootstrap_deltas' in cft_data:
        ci_lo = cft_data['ci_95_low']
        ci_hi = cft_data['ci_95_high']
        c_lo = A * d_fit ** (-2 * ci_hi)  # higher delta = steeper decay
        c_hi = A * d_fit ** (-2 * ci_lo)
        ax.fill_between(d_fit, c_lo, c_hi, alpha=0.12, color='#2196F3',
                        label=rf'95% CI: $\Delta \in [{ci_lo:.4f}, {ci_hi:.4f}]$')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Chord Distance  $d_{\mathrm{chord}}(r) = \frac{L}{\pi}\sin\frac{\pi r}{L}$')
    ax.set_ylabel(r'$|C(r)| = |\langle \sigma_z(0)\sigma_z(r)\rangle_c|$')
    ax.set_title('Chord-Length Correlation Decay')
    ax.legend(loc='lower left', framealpha=0.9)

    if is_demo:
        ax.text(0.5, 0.5, 'SYNTHETIC\nDEMO DATA', transform=ax.transAxes,
                fontsize=36, color='red', alpha=0.15, ha='center', va='center',
                fontweight='bold', rotation=30)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / 'cft_scaling_collapse.svg', format='svg', bbox_inches='tight')
    fig.savefig(output_dir / 'cft_scaling_collapse.png', format='png', bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_dir / 'cft_scaling_collapse.svg'}")


# ═════════════════════════════════════════════════════════════════════════════
#  PLOT 2: ENERGY VARIANCE STABILITY
# ═════════════════════════════════════════════════════════════════════════════

def plot_energy_variance(records: list[dict], output_dir: Path, is_demo: bool = False):
    """Plot normalized variance σ²/E² vs training step."""
    plt.rcParams.update(STYLE)

    steps = np.array([r['step'] for r in records])
    energies = np.array([r['energy_mean'] for r in records])
    variances = np.array([r['energy_variance'] for r in records])

    # Normalized variance
    with np.errstate(divide='ignore', invalid='ignore'):
        norm_var = variances / (energies ** 2)
        norm_var = np.where(np.isfinite(norm_var), norm_var, np.nan)

    # Moving average (window = 5% of total steps)
    window = max(3, len(steps) // 20)
    if len(norm_var) >= window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(norm_var, kernel, mode='valid')
        smooth_steps = steps[window//2 : window//2 + len(smoothed)]
    else:
        smoothed = norm_var
        smooth_steps = steps

    fig, ax1 = plt.subplots(figsize=(8, 6))

    # Primary axis: normalized variance
    color1 = '#E91E63'
    ax1.semilogy(steps, norm_var, color=color1, alpha=0.3, lw=0.8, label=r'$\sigma^2 / E^2$ (raw)')
    ax1.semilogy(smooth_steps, smoothed, color=color1, lw=2.5,
                 label=rf'Moving avg (w={window})')
    ax1.set_xlabel('Training Step')
    ax1.set_ylabel(r'Normalized Variance  $\sigma^2 / E^2$', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)

    # Secondary axis: raw energy
    ax2 = ax1.twinx()
    color2 = '#2196F3'
    ax2.plot(steps, energies, color=color2, alpha=0.6, lw=1.2, label='Energy E')
    ax2.set_ylabel('Variational Energy  E', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)

    # Annotate final variance
    final_nv = norm_var[~np.isnan(norm_var)][-1] if np.any(~np.isnan(norm_var)) else 0
    ax1.annotate(
        rf'$\sigma^2/E^2 = {final_nv:.2e}$',
        xy=(steps[-1], final_nv),
        xytext=(-120, 30), textcoords='offset points', fontsize=11,
        arrowprops=dict(arrowstyle='->', color='gray'),
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray', alpha=0.9),
    )

    ax1.set_title('Energy Variance Stability — SR Optimizer')

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', framealpha=0.9)

    if is_demo:
        ax1.text(0.5, 0.5, 'SYNTHETIC\nDEMO DATA', transform=ax1.transAxes,
                 fontsize=36, color='red', alpha=0.15, ha='center', va='center',
                 fontweight='bold', rotation=30)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / 'sr_energy_variance.svg', format='svg', bbox_inches='tight')
    fig.savefig(output_dir / 'sr_energy_variance.png', format='png', bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_dir / 'sr_energy_variance.svg'}")


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Generate diagnostic gallery from training data',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--log', type=str, default=None,
                        help='Path to training_log.jsonl')
    parser.add_argument('--corr-data', type=str, default=None,
                        help='Path to correlator .npz file (optional)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (default: docs/gallery/)')
    parser.add_argument('--demo', action='store_true',
                        help='Generate from synthetic data (UI check ONLY)')
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    output_dir = Path(args.output) if args.output else project_root / 'docs' / 'gallery'

    if args.demo:
        # ══════════════════════════════════════════════════════════════
        #  MASSIVE WARNING — SYNTHETIC DATA MODE
        # ══════════════════════════════════════════════════════════════
        print()
        print("!" * 70)
        print("!!" + " " * 66 + "!!")
        print("!!  ⚠  WARNING: GENERATING PLOTS USING SYNTHETIC DUMMY DATA  ⚠   !!")
        print("!!" + " " * 66 + "!!")
        print("!!  These plots are for UI/formatting verification ONLY.       !!")
        print("!!  Do NOT use for physics validation or publication.           !!")
        print("!!  Run main_training.py first to generate real physics data.  !!")
        print("!!" + " " * 66 + "!!")
        print("!" * 70)
        print()

        records, corr_data = generate_synthetic_data()
        plot_correlation_decay(corr_data, output_dir, is_demo=True)
        plot_energy_variance(records, output_dir, is_demo=True)
        print(f"\n  Gallery generated (DEMO MODE) → {output_dir}/")
        return

    # ── Require real training data ──
    log_path = None
    if args.log:
        log_path = Path(args.log)
    else:
        # Auto-discover: look for most recent training log
        results_dir = project_root / 'results'
        if results_dir.exists():
            logs = sorted(results_dir.rglob('training_log.jsonl'))
            if logs:
                log_path = logs[-1]
                print(f"  Auto-discovered log: {log_path}")

    if log_path is None or not log_path.exists():
        print()
        print("=" * 70)
        print("  [ERROR] No training log found.")
        print()
        print("  Please execute main_training.py to generate physics data")
        print("  before building the gallery.")
        print()
        print("  Expected location: results/L<N>/training_log.jsonl")
        print()
        print("  Quick start:")
        print("    python main_training.py --lattice-size 6 --n-steps 5000")
        print()
        print("  For formatting checks only, use: --demo")
        print("=" * 70)
        print()
        sys.exit(1)

    # ── Load and generate ──
    records = load_training_log(log_path)
    print(f"  Loaded {len(records)} log entries from {log_path}")

    # Energy variance plot (always available from training log)
    plot_energy_variance(records, output_dir)

    # Correlation decay plot (requires topology data)
    corr_entries = [r for r in records if r.get('cft_delta') is not None]
    if corr_entries and args.corr_data:
        data = np.load(args.corr_data)
        corr_data = {k: data[k] for k in data.files}
        plot_correlation_decay(corr_data, output_dir)
    elif corr_entries:
        print("  [NOTE] Correlation decay plot requires --corr-data .npz file")
        print("         (generated during training with topological diagnostics)")
    else:
        print("  [NOTE] No CFT data in training log. Skipping correlation plot.")
        print("         Run training with --diag-every to generate CFT diagnostics.")

    print(f"\n  Gallery generated → {output_dir}/")


if __name__ == '__main__':
    main()
