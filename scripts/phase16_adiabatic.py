#!/usr/bin/env python3
"""
scripts/phase16_adiabatic.py — Phase 16 Adiabatic Ramp (Archival)
===================================================================
Historical reference implementation of the adiabatic frustration ramp
from Phase 16 of the DPA-AR-NQS development.

Strategy:
    Instead of training directly at J2/J1 = 0.5 (where the sign problem
    is most severe), we adiabatically ramp J2 from 0.0 → 0.5 over a
    series of intermediate steps. At each step, the model is warm-started
    from the previous checkpoint.

    J2 schedule: 0.0 → 0.1 → 0.2 → 0.3 → 0.4 → 0.5

    This was found to improve convergence for larger lattices (L ≥ 10)
    where direct training at J2=0.5 can get trapped in local minima.

Note:
    This approach was superseded in Phase 17 by the improved SR optimizer
    with adaptive diagonal shift, which converges reliably without
    adiabatic ramping for L ≤ 14. Retained here for reproducibility
    and as a fallback for L ≥ 16 experiments.

Usage:
    python scripts/phase16_adiabatic.py --lattice-size 10 --steps-per-stage 2000
"""
from __future__ import annotations

import os
os.environ.setdefault('JAX_ENABLE_X64', 'True')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import netket as nk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import DPA_AR_NQS
from src.lattice_utils import build_j1j2_hamiltonian


# Adiabatic J2 schedule
J2_SCHEDULE = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def run_adiabatic_ramp(args):
    """Execute the adiabatic frustration ramp."""
    L = args.lattice_size
    N = L * L
    output_dir = Path(args.output_dir) / f"adiabatic_L{L}"

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║   DPA-AR-NQS  ·  Phase 16 Adiabatic Frustration Ramp      ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Lattice       : {L}×{L} = {N} sites (PBC)")
    print(f"║  J2 schedule   : {J2_SCHEDULE}")
    print(f"║  Steps/stage   : {args.steps_per_stage}")
    print(f"║  Device        : {jax.devices()[0]}")
    print("╚══════════════════════════════════════════════════════════════╝")

    # Initialize model once — reuse across all stages
    _, hilbert_init, lattice_init = build_j1j2_hamiltonian(L, J1=1.0, J2=0.0)

    model = DPA_AR_NQS(
        hilbert=hilbert_init,
        features=tuple(args.features),
        kernel_size=3,
        dtype=jnp.float32,  # float32 XLA path for portability
    )

    sampler = nk.sampler.MetropolisExchange(
        hilbert_init, graph=lattice_init,
        n_chains=16, sweep_size=N,
    )

    vstate = nk.vqs.MCState(
        sampler=sampler,
        model=model,
        n_samples=args.n_samples,
        n_discard_per_chain=50,
        seed=42,
    )

    optimizer = nk.optimizer.Sgd(learning_rate=args.lr)
    sr = nk.optimizer.SR(diag_shift=0.01, holomorphic=False)

    # ── Adiabatic ramp ──
    for stage_idx, j2 in enumerate(J2_SCHEDULE):
        print(f"\n{'='*60}")
        print(f"  STAGE {stage_idx + 1}/{len(J2_SCHEDULE)}: J2 = {j2:.1f}")
        print(f"{'='*60}")

        H, hilbert, lattice = build_j1j2_hamiltonian(L, J1=1.0, J2=j2)

        gs = nk.driver.VMC(
            H, optimizer, variational_state=vstate, preconditioner=sr,
        )

        t0 = time.time()
        for step in range(args.steps_per_stage):
            gs.advance(1)
            if step % 100 == 0 or step == args.steps_per_stage - 1:
                energy = vstate.expect(H)
                e = float(energy.mean.real)
                v = float(energy.variance.real)
                print(f"    Step {step:>5d} | E = {e:>+14.8f} | Var = {v:.4e}")

        energy = vstate.expect(H)
        dt = time.time() - t0
        print(f"  Stage complete: E = {float(energy.mean.real):+.8f} ({dt:.1f}s)")

    print(f"\n  ✅ Adiabatic ramp complete. Final J2 = {J2_SCHEDULE[-1]}")


def main():
    p = argparse.ArgumentParser(
        description='Phase 16: Adiabatic J2 ramp for DPA-AR-NQS',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('-L', '--lattice-size', type=int, default=6)
    p.add_argument('--features', type=int, nargs='+', default=[64, 64, 64, 64])
    p.add_argument('--n-samples', type=int, default=4096)
    p.add_argument('--steps-per-stage', type=int, default=2000)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--output-dir', type=str, default='results')
    args = p.parse_args()
    run_adiabatic_ramp(args)


if __name__ == '__main__':
    main()
