#!/usr/bin/env python3
"""
scripts/phase17_compiler_test.py — Standalone Triton VJP Kernel Verification
==============================================================================
Isolates and tests the custom float64 Triton kernels WITHOUT requiring
NetKet, Flax, or any training infrastructure. This script proves that the
XLA-bypassing Triton backward pass is numerically identical to a pure-NumPy
reference implementation.

Tests:
    1. Forward correctness:   max|y_triton - y_numpy| < 1e-12
    2. Backward dx:           max|dx_triton - dx_numpy| < 1e-12
    3. Backward dw:           max|dw_triton - dw_numpy| < 1e-12
    4. JIT round-trip:        value_and_grad through @jax.jit
    5. Dtype preservation:    all outputs remain float64
    6. Causality:             upper triangle of Jacobian is zero

Usage:
    python scripts/phase17_compiler_test.py
    python scripts/phase17_compiler_test.py --dilation 6 --seq-len 36

Requires: JAX, Triton, jax-triton (NO NetKet/Flax needed)
"""
from __future__ import annotations

import os
os.environ.setdefault('JAX_ENABLE_X64', 'True')

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.custom_vjp import run_verification


def main():
    p = argparse.ArgumentParser(
        description='Standalone Triton VJP kernel verification',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('-B', '--batch', type=int, default=2)
    p.add_argument('--c-in', type=int, default=4)
    p.add_argument('--c-out', type=int, default=8)
    p.add_argument('-L', '--seq-len', type=int, default=32)
    p.add_argument('-K', '--kernel-size', type=int, default=3)
    p.add_argument('-d', '--dilation', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║   Phase 17 Compiler Test — Triton VJP Kernel Verification  ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # Test 1: Default configuration
    print("\n  [Test 1/2] Default config:")
    run_verification(
        B=args.batch, C_in=args.c_in, C_out=args.c_out,
        L=args.seq_len, K=args.kernel_size, dilation=args.dilation,
        seed=args.seed,
    )

    # Test 2: Lattice-scale dilation (simulates L=6 flattened lattice)
    print("  [Test 2/2] Lattice-scale dilation (d=L for 6×6):")
    run_verification(
        B=2, C_in=2, C_out=4, L=36, K=3, dilation=6, seed=args.seed,
    )

    print("  ✅ All Triton VJP kernel tests passed.\n")


if __name__ == '__main__':
    main()
