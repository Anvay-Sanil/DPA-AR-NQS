#!/usr/bin/env python3
"""
scripts/validate_vs_ed.py — Exact Diagonalization Validation Suite
===================================================================
Benchmarks DPA-AR-NQS against Lanczos ED on a 4x4 Heisenberg lattice.

Two sequential tests:
    1. SANITY CHECK:      J1=1.0, J2=0.0 (Marshall-positive, trivial signs)
    2. FRUSTRATION PROOF:  J1=1.0, J2=0.5 (proves decoupled phase head works)

Output: scripts/ed_convergence.svg and .png with PASS/FAIL at 10^{-6}.
"""
from __future__ import annotations
import os
os.environ.setdefault('JAX_ENABLE_X64', 'True')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import argparse, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import netket as nk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.models import DPA_AR_NQS


def build_hamiltonian(L, J1, J2):
    lattice = nk.graph.Square(L, pbc=True)
    hilbert = nk.hilbert.Spin(s=0.5, N=lattice.n_nodes)
    H = nk.operator.Heisenberg(hilbert, graph=lattice, J=J1)
    if abs(J2) > 1e-12:
        nnn = []
        for y in range(L):
            for x in range(L):
                s = y * L + x
                nnn.append([s, ((y+1)%L)*L + (x+1)%L])
                nnn.append([s, ((y+1)%L)*L + (x-1+L)%L])
        H += nk.operator.Heisenberg(hilbert, graph=nk.graph.Graph(edges=nnn), J=J2)
    return H, hilbert, lattice


def compute_ed_energy(H):
    print("  Running Lanczos ED...")
    t0 = time.time()
    evals, _ = nk.exact.lanczos_ed(H, k=1, compute_eigenvectors=False)
    e_ed = float(evals[0])
    print(f"  ED ground state: E0 = {e_ed:.10f}  ({time.time()-t0:.2f}s)")
    return e_ed


def run_vmc(H, hilbert, lattice, e_ed, label, n_steps, n_samples, lr, seed):
    L = int(np.sqrt(hilbert.size))
    N = hilbert.size
    model = DPA_AR_NQS(
        hilbert=hilbert, features=(32,32,32),
        kernel_size=3, dtype=jnp.float32,
    )
    sampler = nk.sampler.MetropolisExchange(
        hilbert, graph=lattice, n_chains=16, sweep_size=N,
    )
    vstate = nk.vqs.MCState(
        sampler=sampler, model=model, n_samples=n_samples,
        n_discard_per_chain=50, seed=seed,
    )
    n_params = sum(x.size for x in jax.tree.leaves(vstate.parameters))
    print(f"  Parameters: {n_params:,}")

    gs = nk.driver.VMC(
        H, nk.optimizer.Sgd(learning_rate=lr),
        variational_state=vstate,
        preconditioner=nk.optimizer.SR(diag_shift=0.01, holomorphic=False),
    )

    steps, energies, errors, variances, rel_errors = [], [], [], [], []
    t0 = time.time()
    log_every = max(1, n_steps // 200)

    for step in range(n_steps):
        gs.advance(1)
        if step % log_every == 0 or step == n_steps - 1:
            energy = vstate.expect(H)
            e_m = float(energy.mean.real)
            e_v = float(energy.variance.real)
            e_e = float(energy.error_of_mean.real)
            r_e = abs(e_m - e_ed) / abs(e_ed)
            steps.append(step); energies.append(e_m)
            errors.append(e_e); variances.append(e_v)
            rel_errors.append(r_e)
            mk = "P" if r_e < 1e-6 else "."
            print(f"    {mk} Step {step:>5d} | E={e_m:>+14.8f} | dE/E={r_e:.2e} | t={time.time()-t0:.1f}s")

    return dict(steps=np.array(steps), energies=np.array(energies),
                errors=np.array(errors), variances=np.array(variances),
                relative_errors=np.array(rel_errors), e_ed=e_ed,
                label=label, final_rel_err=rel_errors[-1])


def generate_plot(results, output_dir):
    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 11, 'axes.grid': True,
        'grid.alpha': 0.3, 'grid.linestyle': '--', 'savefig.dpi': 300,
    })
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(7*n, 10), sharex='col', squeeze=False)
    colors = ['#2196F3', '#E91E63']
    ed_colors = ['#4CAF50', '#FF9800']

    for col, res in enumerate(results):
        ax_t = axes[0, col]
        ax_t.plot(res['steps'], res['energies'], color=colors[col], lw=1.2, label='DPA-AR-NQS')
        ax_t.fill_between(res['steps'], res['energies']-res['errors'],
                          res['energies']+res['errors'], alpha=0.15, color=colors[col])
        ax_t.axhline(res['e_ed'], color=ed_colors[col], ls='--', lw=2, label=f"ED: {res['e_ed']:.8f}")
        ax_t.set_ylabel('Energy E'); ax_t.set_title(res['label'], fontweight='bold')
        ax_t.legend(loc='upper right')

        ax_b = axes[1, col]
        ax_b.semilogy(res['steps'], res['relative_errors'], color=colors[col], lw=1.2)
        ax_b.axhline(1e-6, color='#F44336', ls=':', lw=1.5, label='Target: 1e-6')
        ax_b.set_xlabel('VMC Step'); ax_b.set_ylabel('|dE/E0|')
        ax_b.set_ylim(bottom=1e-8); ax_b.legend()

        v = "PASS" if res['final_rel_err'] < 1e-6 else "FAIL"
        c = '#4CAF50' if v == "PASS" else '#F44336'
        ax_b.annotate(f"{v}\n|dE/E|={res['final_rel_err']:.2e}",
                      xy=(res['steps'][-1], res['final_rel_err']),
                      xytext=(-80, 30), textcoords='offset points', fontsize=10,
                      fontweight='bold', color=c,
                      arrowprops=dict(arrowstyle='->', color='gray'),
                      bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='gray', alpha=0.9))

    fig.suptitle('DPA-AR-NQS  ·  Exact Diagonalization Validation\n4x4 Heisenberg (N=16, dim=65536)',
                 fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / 'ed_convergence.svg', format='svg', bbox_inches='tight')
    fig.savefig(output_dir / 'ed_convergence.png', format='png', bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Plot saved to {output_dir / 'ed_convergence.svg'}")


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--samples', type=int, default=2048)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    L = 4

    print("\n" + "="*66)
    print("  DPA-AR-NQS  ·  Exact Diagonalization Validation Suite")
    print(f"  Lattice: {L}x{L}={L*L} sites | Hilbert dim: {2**(L*L):,} | Device: {jax.devices()[0]}")
    print("="*66)

    results = []

    # TEST 1: Unfrustrated sanity check
    print(f"\n{'='*66}\n  TEST 1: Sanity — J1=1.0, J2=0.0 (Marshall-positive)\n{'='*66}")
    H1, hi1, la1 = build_hamiltonian(L, 1.0, 0.0)
    results.append(run_vmc(H1, hi1, la1, compute_ed_energy(H1),
                           "Sanity: J1=1.0, J2=0.0", args.steps, args.samples, args.lr, args.seed))

    # TEST 2: Frustrated proof
    print(f"\n{'='*66}\n  TEST 2: Proof — J1=1.0, J2=0.5 (maximally frustrated)\n{'='*66}")
    H2, hi2, la2 = build_hamiltonian(L, 1.0, 0.5)
    results.append(run_vmc(H2, hi2, la2, compute_ed_energy(H2),
                           "Proof: J1=1.0, J2=0.5", args.steps, args.samples, args.lr, args.seed))

    generate_plot(results, Path(__file__).resolve().parent)

    # VERDICT
    print(f"\n{'='*66}\n  FINAL VERDICT\n{'='*66}")
    all_pass = True
    for r in results:
        ok = r['final_rel_err'] < 1e-6
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {r['label']}  |dE/E|={r['final_rel_err']:.2e}")
        if not ok: all_pass = False

    sys.exit(0 if all_pass else 1)

if __name__ == '__main__':
    main()
