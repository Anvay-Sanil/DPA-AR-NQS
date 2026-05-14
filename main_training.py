#!/usr/bin/env python3
"""
main_training.py — Phase 17 Training Orchestrator for DPA-AR-NQS
=================================================================
Solves the 2D J1-J2 frustrated AFM Heisenberg model at J2/J1 = 0.5
using Matrix-Free Stochastic Reconfiguration via Conjugate Gradient.

Environment variables (set before import):
    JAX_ENABLE_X64=True              — strict float64
    XLA_PYTHON_CLIENT_PREALLOCATE=false — no greedy GPU memory alloc
"""
from __future__ import annotations

import os
os.environ.setdefault('JAX_ENABLE_X64', 'True')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import argparse
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

import netket as nk

from src.models import DPA_AR_NQS
from src.topology import extract_cft_scaling_dimension, print_topological_report


# ═══════════════════════════════════════════════════════════════════════════
#  HAMILTONIAN CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════

def build_j1j2_hamiltonian(L: int, J1: float = 1.0, J2: float = 0.5):
    """Construct H = J1 Σ_{⟨ij⟩} S·S + J2 Σ_{⟨⟨ij⟩⟩} S·S on L×L square lattice.

    Returns:
        (H, hilbert, lattice) tuple.
    """
    lattice = nk.graph.Square(L, pbc=True)
    hilbert = nk.hilbert.Spin(s=0.5, N=lattice.n_nodes)

    # ── J1: nearest-neighbor bonds ──
    H = nk.operator.Heisenberg(hilbert, graph=lattice, J=J1)

    # ── J2: next-nearest-neighbor (diagonal) bonds ──
    nnn_edges = []
    for y in range(L):
        for x in range(L):
            site = y * L + x
            # Two diagonal directions: (+1,+1) and (-1,+1) with PBC
            nnn_edges.append([site, ((y + 1) % L) * L + (x + 1) % L])
            nnn_edges.append([site, ((y + 1) % L) * L + (x - 1 + L) % L])

    nnn_graph = nk.graph.Graph(edges=nnn_edges)
    H += nk.operator.Heisenberg(hilbert, graph=nnn_graph, J=J2)

    return H, hilbert, lattice


# ═══════════════════════════════════════════════════════════════════════════
#  CHECKPOINTING
# ═══════════════════════════════════════════════════════════════════════════

def _ckpt_path(output_dir: Path, step: int) -> Path:
    return output_dir / f"checkpoint_step_{step:06d}.pkl"


def save_checkpoint(vstate, step: int, metrics: dict, output_dir: Path):
    """Serialize variational parameters + training metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = _ckpt_path(output_dir, step)

    payload = {
        'step': step,
        'params': jax.tree.map(lambda x: np.asarray(x), vstate.parameters),
        'model_state': jax.tree.map(lambda x: np.asarray(x), vstate.model_state)
                       if vstate.model_state else {},
        'metrics': metrics,
        'timestamp': datetime.now().isoformat(),
    }
    # Atomic write: write to tmp then rename
    tmp_path = path.with_suffix('.tmp')
    with open(tmp_path, 'wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.rename(path)

    # Keep a symlink to latest
    latest = output_dir / "checkpoint_latest.pkl"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(path.name)

    print(f"  💾 Checkpoint saved: {path.name}")
    return path


def load_checkpoint(vstate, output_dir: Path) -> int:
    """Load latest checkpoint and return the step number. Returns 0 if none."""
    latest = output_dir / "checkpoint_latest.pkl"
    if not latest.exists():
        return 0

    target = latest.resolve() if latest.is_symlink() else latest
    with open(target, 'rb') as f:
        payload = pickle.load(f)

    vstate.parameters = jax.tree.map(jnp.array, payload['params'])
    if payload.get('model_state'):
        vstate.model_state = jax.tree.map(jnp.array, payload['model_state'])

    step = payload['step']
    print(f"  ♻  Resumed from checkpoint at step {step} ({payload['timestamp']})")
    return step


# ═══════════════════════════════════════════════════════════════════════════
#  ENERGY LOGGING
# ═══════════════════════════════════════════════════════════════════════════

class TrainingLogger:
    """Appends energy + diagnostics to a JSON-lines file for post-processing."""

    def __init__(self, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        self.path = output_dir / "training_log.jsonl"
        self.records = []

    def log(self, step: int, energy_mean: float, energy_var: float,
            energy_err: float, cft_data: dict | None = None, elapsed: float = 0.0):
        record = {
            'step': step,
            'energy_mean': energy_mean,
            'energy_variance': energy_var,
            'energy_error': energy_err,
            'wall_time_s': elapsed,
        }
        if cft_data is not None:
            record['cft_delta'] = float(cft_data['delta']) if not np.isnan(cft_data['delta']) else None
            record['cft_r_squared'] = float(cft_data['r_squared'])

        self.records.append(record)
        with open(self.path, 'a') as f:
            f.write(json.dumps(record) + '\n')

    def summary(self):
        if not self.records:
            return
        best = min(self.records, key=lambda r: r['energy_mean'])
        print(f"\n  📊 Best energy: E = {best['energy_mean']:.8f} at step {best['step']}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════

def train(args):
    """Execute the DPA-AR-NQS training campaign."""
    L = args.lattice_size
    N = L * L
    output_dir = Path(args.output_dir) / f"L{L}"

    # ── Print banner ──
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║   DPA-AR-NQS  ·  J1-J2 Heisenberg  ·  Phase 17 Training   ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Lattice       : {L}×{L} = {N} sites (PBC)                 ")
    print(f"║  J2/J1         : 0.5 (maximally frustrated)                ")
    print(f"║  Features      : {args.features}                           ")
    print(f"║  Kernel size   : {args.kernel_size}                        ")
    print(f"║  Samples       : {args.n_samples}                          ")
    print(f"║  SR diag_shift : {args.sr_diag_shift}                      ")
    print(f"║  Learning rate : {args.lr}                                 ")
    print(f"║  Precision     : float64 (Triton VJP)                      ")
    print(f"║  Device        : {jax.devices()[0]}                        ")
    print(f"║  Output        : {output_dir}                              ")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()

    # ── 1. Build Hamiltonian ──
    print("  [1/5] Building J1-J2 Hamiltonian...")
    H, hilbert, lattice = build_j1j2_hamiltonian(L, J1=1.0, J2=0.5)

    # ── 2. Create model ──
    print("  [2/5] Initializing DPA-AR-NQS model...")
    model = DPA_AR_NQS(
        hilbert=hilbert,
        features=tuple(args.features),
        kernel_size=args.kernel_size,
        dtype=jnp.float64,
    )

    # ── 3. Sampler ──
    # MetropolisExchange preserves total Sz sector and is compatible with
    # Heisenberg symmetry. For O(1) AR direct sampling, the model would
    # need to implement nk.models.AbstractARNN.conditionals().
    print("  [3/5] Configuring sampler...")
    sampler = nk.sampler.MetropolisExchange(
        hilbert,
        graph=lattice,
        n_chains=args.n_chains,
        sweep_size=N,  # one full sweep = N single-spin exchanges
    )

    # ── 4. Variational state ──
    print("  [4/5] Building variational state...")
    vstate = nk.vqs.MCState(
        sampler=sampler,
        model=model,
        n_samples=args.n_samples,
        n_discard_per_chain=args.n_discard,
        seed=args.seed,
    )
    n_params = sum(x.size for x in jax.tree.leaves(vstate.parameters))
    print(f"         Parameters: {n_params:,}")

    # ── 5. Optimizer: SGD + Matrix-Free SR (CG) ──
    # SR uses the Quantum Geometric Tensor (Fubini-Study metric) to
    # precondition gradients. The CG solver avoids explicit QGT
    # materialization: O(N_params * N_samples) instead of O(N_params^2).
    # Strict float64 in the CG solver protects the Riemannian geometry
    # of the Stiefel manifold from numerical collapse.
    print("  [5/5] Configuring SR optimizer (CG solver, float64)...")
    optimizer = nk.optimizer.Sgd(learning_rate=args.lr)
    sr = nk.optimizer.SR(
        diag_shift=args.sr_diag_shift,
        holomorphic=False,  # real parameters, complex output
    )

    # ── VMC Driver ──
    gs = nk.driver.VMC(
        H,
        optimizer,
        variational_state=vstate,
        preconditioner=sr,
    )

    # ── Resume from checkpoint if available ──
    start_step = load_checkpoint(vstate, output_dir)

    # ── Training loop ──
    logger = TrainingLogger(output_dir)
    t_start = time.time()

    print(f"\n  🚀 Starting training from step {start_step}...\n")

    for step in range(start_step, args.n_steps):
        t_step = time.time()

        # Single VMC optimization step
        gs.advance(1)

        # ── Periodic logging ──
        if step % args.log_every == 0 or step == args.n_steps - 1:
            energy = vstate.expect(H)
            e_mean = energy.mean.real
            e_var = energy.variance.real
            e_err = energy.error_of_mean.real
            elapsed = time.time() - t_start

            print(
                f"  Step {step:>6d} │ E = {e_mean:>+13.8f} "
                f"± {e_err:.2e} │ Var = {e_var:.4e} │ "
                f"t = {elapsed:.1f}s"
            )
            logger.log(step, e_mean, e_var, e_err, elapsed=elapsed)

        # ── Periodic topological diagnostics ──
        if step % args.diag_every == 0 and step > 0:
            try:
                vstate.sample()  # ensure fresh samples
                cft_data = extract_cft_scaling_dimension(vstate, L)
                energy = vstate.expect(H)
                print_topological_report(
                    cft_data, energy.mean.real, step=step,
                )
                logger.log(
                    step, energy.mean.real, energy.variance.real,
                    energy.error_of_mean.real, cft_data=cft_data,
                    elapsed=time.time() - t_start,
                )
            except Exception as exc:
                print(f"  ⚠ Diagnostics failed at step {step}: {exc}")

        # ── Periodic checkpointing ──
        if step % args.ckpt_every == 0 and step > 0:
            energy = vstate.expect(H)
            save_checkpoint(
                vstate, step,
                metrics={'energy': energy.mean.real},
                output_dir=output_dir,
            )

    # ── Final checkpoint + summary ──
    energy = vstate.expect(H)
    save_checkpoint(
        vstate, args.n_steps,
        metrics={'energy': energy.mean.real},
        output_dir=output_dir,
    )
    logger.summary()

    print("\n  ✅ Training complete.\n")


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="DPA-AR-NQS trainer for the J1-J2 Heisenberg model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Lattice
    p.add_argument('-L', '--lattice-size', type=int, default=6,
                   choices=[6, 8, 10, 12, 14],
                   help='Linear dimension of the L×L square lattice')

    # Architecture
    p.add_argument('--features', type=int, nargs='+', default=[64, 64, 64, 64],
                   help='Channel widths for each conv layer')
    p.add_argument('--kernel-size', type=int, default=3,
                   help='Convolutional kernel spatial extent')

    # Sampling
    p.add_argument('--n-samples', type=int, default=4096,
                   help='MC samples per optimization step')
    p.add_argument('--n-chains', type=int, default=16,
                   help='Number of parallel Markov chains')
    p.add_argument('--n-discard', type=int, default=100,
                   help='Burn-in samples discarded per chain')

    # Optimizer
    p.add_argument('--lr', type=float, default=0.01,
                   help='SGD learning rate (SR-preconditioned)')
    p.add_argument('--sr-diag-shift', type=float, default=0.01,
                   help='SR diagonal regularization (λ in S + λI)')
    p.add_argument('--n-steps', type=int, default=5000,
                   help='Total optimization steps')

    # Logging / diagnostics
    p.add_argument('--log-every', type=int, default=10,
                   help='Log energy every N steps')
    p.add_argument('--diag-every', type=int, default=200,
                   help='Run topological diagnostics every N steps')
    p.add_argument('--ckpt-every', type=int, default=500,
                   help='Save checkpoint every N steps')

    # I/O
    p.add_argument('--output-dir', type=str, default='results',
                   help='Output directory for logs and checkpoints')
    p.add_argument('--seed', type=int, default=42,
                   help='PRNG seed for reproducibility')

    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
