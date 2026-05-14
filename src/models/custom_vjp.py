"""
custom_vjp.py — Float64 Dilated Causal Convolution with Triton VJP for JAX
=============================================================================
Physics Context:
    DPA-AR-NQS for the 2D J1-J2 frustrated antiferromagnetic Heisenberg model.
    Dilated causal convolutions map the 2D lattice (L×L) into a 1D autoregressive
    sequence, requiring dilation factors d=1,2,4,...,L,L+1,... to "look back"
    across previous rows. The Matrix-Free SR optimizer demands strict float64
    throughout the entire forward+backward pass.

XLA Bypass:
    XLA's conv VJP raises NotImplementedError for float64 on CUDA. We write
    the backward pass entirely in OpenAI Triton, bound to JAX via jax_triton.

Target Hardware:
    NVIDIA A100 — FP64 runs on CUDA cores (19.5 TFLOPS), NOT Tensor Cores.
    All accumulators and pointers use tl.float64. No TF32/FP16 casts anywhere.

Tensor Layout:  NCL  (Batch, Channels, Length)
    x: (B, C_in,  L)    — input spin-configuration embeddings
    w: (C_out, C_in, K) — convolutional filters
    y: (B, C_out, L)    — output activations

Dilated Causal Convolution — Forward:
    y[b, co, t] = Σ_{ci,k} x[b, ci, t - k*d] · w[co, ci, k]
    where x[..., t-k*d] = 0  when  t - k*d < 0   (causal zero-padding)

Backward ∂L/∂x (grad_input):
    dx[b, ci, t] = Σ_{co,k} dy[b, co, t + k*d] · w[co, ci, k]
    where dy[..., t+k*d] = 0  when  t + k*d ≥ L

Backward ∂L/∂w (grad_weights):
    dw[co, ci, k] = Σ_{b,t} dy[b, co, t] · x[b, ci, t - k*d]
    where x[..., t-k*d] = 0  when  t - k*d < 0
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import triton
import triton.language as tl

import jax_triton as jt

# ── JAX float64 gate ────────────────────────────────────────────────────────
jax.config.update("jax_enable_x64", True)

# ── A100-tuned block sizes ──────────────────────────────────────────────────
# BLOCK_L=128: 128×8B = 1KB per vector load, fits well in 192KB L1 cache.
# BLOCK_L_DW=64: smaller to ease register pressure in the double reduction.
_BLOCK_L_FWD = 128
_BLOCK_L_BDX = 128
_BLOCK_L_BDW = 64


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION 1 — TRITON KERNELS
# ═══════════════════════════════════════════════════════════════════════════

@triton.jit
def _causal_conv_fwd_kernel(
    # ── pointers: x, w are inputs; y is the implicit output ──
    x_ptr, w_ptr, y_ptr,
    # ── dimensions ──
    B, C_in, C_out, L, K, dilation,
    # ── element strides for x (B, C_in, L) ──
    s_xb, s_xc, s_xl,
    # ── element strides for w (C_out, C_in, K) ──
    s_wco, s_wci, s_wk,
    # ── element strides for y (B, C_out, L) ──
    s_yb, s_yco, s_yl,
    # ── compile-time constant ──
    BLOCK_L: tl.constexpr,
):
    """Forward: y[b,co,t] = Σ_{ci,k} x[b,ci,t-k*d] · w[co,ci,k]"""
    pid_b  = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_l  = tl.program_id(2)

    # Output position offsets for this tile
    t = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)  # (BLOCK_L,)
    t_mask = t < L

    # Accumulator — strict float64
    acc = tl.zeros((BLOCK_L,), dtype=tl.float64)

    for ci in range(C_in):
        for k in range(K):
            # Source position with dilation: t - k*dilation
            src = t - k * dilation
            valid = (src >= 0) & t_mask

            # Load x[b, ci, src] with causal masking
            x_off = pid_b * s_xb + ci * s_xc + src * s_xl
            x_val = tl.load(x_ptr + x_off, mask=valid, other=0.0).to(tl.float64)

            # Load scalar weight w[co, ci, k]
            w_off = pid_co * s_wco + ci * s_wci + k * s_wk
            w_val = tl.load(w_ptr + w_off).to(tl.float64)

            acc += x_val * w_val

    # Store y[b, co, t]
    y_off = pid_b * s_yb + pid_co * s_yco + t * s_yl
    tl.store(y_ptr + y_off, acc, mask=t_mask)


@triton.jit
def _causal_conv_bwd_dx_kernel(
    # ── pointers: dy, w are inputs; dx is output ──
    dy_ptr, w_ptr, dx_ptr,
    # ── dimensions ──
    B, C_in, C_out, L, K, dilation,
    # ── strides for dy (B, C_out, L) ──
    s_dyb, s_dyco, s_dyl,
    # ── strides for w (C_out, C_in, K) ──
    s_wco, s_wci, s_wk,
    # ── strides for dx (B, C_in, L) ──
    s_dxb, s_dxci, s_dxl,
    BLOCK_L: tl.constexpr,
):
    """Backward dx: dx[b,ci,t] = Σ_{co,k} dy[b,co,t+k*d] · w[co,ci,k]
    Anti-causal shift: we look *forward* by k*dilation in the dy tensor.
    """
    pid_b  = tl.program_id(0)
    pid_ci = tl.program_id(1)
    pid_l  = tl.program_id(2)

    t = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    t_mask = t < L

    acc = tl.zeros((BLOCK_L,), dtype=tl.float64)

    for co in range(C_out):
        for k in range(K):
            # Anti-causal target: t + k*dilation
            dy_pos = t + k * dilation
            valid = (dy_pos < L) & t_mask

            dy_off = pid_b * s_dyb + co * s_dyco + dy_pos * s_dyl
            dy_val = tl.load(dy_ptr + dy_off, mask=valid, other=0.0).to(tl.float64)

            w_off = co * s_wco + pid_ci * s_wci + k * s_wk
            w_val = tl.load(w_ptr + w_off).to(tl.float64)

            acc += dy_val * w_val

    dx_off = pid_b * s_dxb + pid_ci * s_dxci + t * s_dxl
    tl.store(dx_ptr + dx_off, acc, mask=t_mask)


@triton.jit
def _causal_conv_bwd_dw_kernel(
    # ── pointers: dy, x are inputs; dw is output ──
    dy_ptr, x_ptr, dw_ptr,
    # ── dimensions ──
    B, C_in, C_out, L, K, dilation,
    # ── strides for dy (B, C_out, L) ──
    s_dyb, s_dyco, s_dyl,
    # ── strides for x (B, C_in, L) ──
    s_xb, s_xci, s_xl,
    # ── strides for dw (C_out, C_in, K) ──
    s_dwco, s_dwci, s_dwk,
    BLOCK_L: tl.constexpr,
):
    """Backward dw: dw[co,ci,k] = Σ_{b,t} dy[b,co,t] · x[b,ci,t-k*d]
    Each program handles exactly one weight element (co, ci, k) and reduces
    over the full (B, L) space via tiled summation.
    """
    co = tl.program_id(0)
    ci = tl.program_id(1)
    k  = tl.program_id(2)

    # Scalar accumulator — Triton compiles to an FP64 register.
    # tl.sum() of float64 block returns float64; Python float promotes.
    acc = 0.0

    for b in range(B):
        # Tile over the sequence dimension
        for l_start in range(0, L, BLOCK_L):
            offs = l_start + tl.arange(0, BLOCK_L)
            mask = offs < L

            # dy[b, co, t]
            dy_off = b * s_dyb + co * s_dyco + offs * s_dyl
            dy_val = tl.load(dy_ptr + dy_off, mask=mask, other=0.0).to(tl.float64)

            # x[b, ci, t - k*dilation]  with causal boundary
            src = offs - k * dilation
            src_valid = (src >= 0) & mask
            x_off = b * s_xb + ci * s_xci + src * s_xl
            x_val = tl.load(x_ptr + x_off, mask=src_valid, other=0.0).to(tl.float64)

            # Block dot-product, reduced to scalar
            acc += tl.sum(dy_val * x_val, axis=0)

    # Store the single weight gradient
    dw_off = co * s_dwco + ci * s_dwci + k * s_dwk
    tl.store(dw_ptr + dw_off, acc)


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION 2 — PYTHON WRAPPERS  (Triton → JAX via jax_triton.triton_call)
# ═══════════════════════════════════════════════════════════════════════════

def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _triton_fwd(x: jax.Array, w: jax.Array, dilation: int) -> jax.Array:
    """Dispatch the forward Triton kernel."""
    B, C_in, L = x.shape
    C_out, C_in_w, K = w.shape
    assert C_in == C_in_w, f"Channel mismatch: x has {C_in}, w has {C_in_w}"

    # C-contiguous element strides
    s_xb, s_xc, s_xl = C_in * L, L, 1
    s_wco, s_wci, s_wk = C_in * K, K, 1
    s_yb, s_yco, s_yl = C_out * L, L, 1

    BL = _BLOCK_L_FWD
    grid = (B, C_out, _cdiv(L, BL))

    return jt.triton_call(
        x, w,
        kernel=_causal_conv_fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((B, C_out, L), jnp.float64),
        grid=grid,
        B=B, C_in=C_in, C_out=C_out, L=L, K=K, dilation=dilation,
        s_xb=s_xb, s_xc=s_xc, s_xl=s_xl,
        s_wco=s_wco, s_wci=s_wci, s_wk=s_wk,
        s_yb=s_yb, s_yco=s_yco, s_yl=s_yl,
        BLOCK_L=BL,
    )


def _triton_bwd_dx(
    dy: jax.Array, w: jax.Array, x_shape: tuple, dilation: int,
) -> jax.Array:
    """Dispatch the backward-dx Triton kernel."""
    B, C_in, L = x_shape
    C_out, _, K = w.shape

    s_dyb, s_dyco, s_dyl = C_out * L, L, 1
    s_wco, s_wci, s_wk = C_in * K, K, 1
    s_dxb, s_dxci, s_dxl = C_in * L, L, 1

    BL = _BLOCK_L_BDX
    grid = (B, C_in, _cdiv(L, BL))

    return jt.triton_call(
        dy, w,
        kernel=_causal_conv_bwd_dx_kernel,
        out_shape=jax.ShapeDtypeStruct(x_shape, jnp.float64),
        grid=grid,
        B=B, C_in=C_in, C_out=C_out, L=L, K=K, dilation=dilation,
        s_dyb=s_dyb, s_dyco=s_dyco, s_dyl=s_dyl,
        s_wco=s_wco, s_wci=s_wci, s_wk=s_wk,
        s_dxb=s_dxb, s_dxci=s_dxci, s_dxl=s_dxl,
        BLOCK_L=BL,
    )


def _triton_bwd_dw(
    dy: jax.Array, x: jax.Array, w_shape: tuple, dilation: int,
) -> jax.Array:
    """Dispatch the backward-dw Triton kernel."""
    B, C_in, L = x.shape
    C_out, _, K = w_shape

    s_dyb, s_dyco, s_dyl = C_out * L, L, 1
    s_xb, s_xci, s_xl = C_in * L, L, 1
    s_dwco, s_dwci, s_dwk = C_in * K, K, 1

    BL = _BLOCK_L_BDW
    grid = (C_out, C_in, K)

    return jt.triton_call(
        dy, x,
        kernel=_causal_conv_bwd_dw_kernel,
        out_shape=jax.ShapeDtypeStruct(w_shape, jnp.float64),
        grid=grid,
        B=B, C_in=C_in, C_out=C_out, L=L, K=K, dilation=dilation,
        s_dyb=s_dyb, s_dyco=s_dyco, s_dyl=s_dyl,
        s_xb=s_xb, s_xci=s_xci, s_xl=s_xl,
        s_dwco=s_dwco, s_dwci=s_dwci, s_dwk=s_dwk,
        BLOCK_L=BL,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION 3 — JAX CUSTOM VJP BINDING
# ═══════════════════════════════════════════════════════════════════════════
#
#  dilation is an integer (non-differentiable) → nondiff_argnums=(2,).
#  With nondiff_argnums, the bwd rule signature is:
#      bwd(nondiff_arg_0, residuals, cotangent)
#  i.e. dilation comes FIRST, then (x, w), then dy.
# ═══════════════════════════════════════════════════════════════════════════

@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def causal_conv_f64(
    x: jax.Array,
    w: jax.Array,
    dilation: int = 1,
) -> jax.Array:
    """Float64 dilated causal convolution with XLA-bypassing Triton VJP.

    Args:
        x: Input tensor, shape (B, C_in, L), dtype float64.
        w: Weight tensor, shape (C_out, C_in, K), dtype float64.
        dilation: Dilation factor (1, 2, 4, L, L+1, …).

    Returns:
        Output tensor, shape (B, C_out, L), dtype float64.
    """
    return _triton_fwd(x, w, dilation)


def _causal_conv_f64_fwd(x, w, dilation):
    """Forward rule: compute output and save residuals for backward."""
    y = _triton_fwd(x, w, dilation)
    # Residuals: save x and w for gradient computation.
    # This is the minimum set needed by both bwd_dx and bwd_dw.
    return y, (x, w)


def _causal_conv_f64_bwd(dilation, res, g):
    """Backward rule: compute VJP using Triton kernels.

    Args:
        dilation: The non-differentiable dilation factor (comes first
                  because of nondiff_argnums).
        res: Tuple (x, w) saved from the forward pass.
        g: The upstream cotangent (dy), shape (B, C_out, L).

    Returns:
        Tuple (dx, dw) matching the shapes of (x, w).
    """
    x, w = res
    dy = g
    dx = _triton_bwd_dx(dy, w, x.shape, dilation)
    dw = _triton_bwd_dw(dy, x, w.shape, dilation)
    return dx, dw


# Register the VJP rules
causal_conv_f64.defvjp(_causal_conv_f64_fwd, _causal_conv_f64_bwd)


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION 4 — NUMPY REFERENCE IMPLEMENTATION (for verification only)
# ═══════════════════════════════════════════════════════════════════════════

def _numpy_causal_conv_f64(x_np, w_np, dilation=1):
    """Pure-NumPy reference: dilated causal convolution in float64.

    Used exclusively for gradient-checking against the Triton kernels.
    This is deliberately written as explicit loops for clarity, not speed.
    """
    B, C_in, L = x_np.shape
    C_out, _, K = w_np.shape
    y = np.zeros((B, C_out, L), dtype=np.float64)

    for b in range(B):
        for co in range(C_out):
            for t in range(L):
                val = 0.0
                for ci in range(C_in):
                    for k in range(K):
                        src = t - k * dilation
                        if src >= 0:
                            val += x_np[b, ci, src] * w_np[co, ci, k]
                y[b, co, t] = val
    return y


def _numpy_causal_conv_bwd(x_np, w_np, dy_np, dilation=1):
    """Pure-NumPy reference backward pass for verification."""
    B, C_in, L = x_np.shape
    C_out, _, K = w_np.shape

    dx = np.zeros_like(x_np)
    dw = np.zeros_like(w_np)

    for b in range(B):
        for ci in range(C_in):
            for t in range(L):
                for co in range(C_out):
                    for k in range(K):
                        dy_pos = t + k * dilation
                        if dy_pos < L:
                            dx[b, ci, t] += dy_np[b, co, dy_pos] * w_np[co, ci, k]

    for co in range(C_out):
        for ci in range(C_in):
            for k in range(K):
                for b in range(B):
                    for t in range(L):
                        src = t - k * dilation
                        if src >= 0:
                            dw[co, ci, k] += dy_np[b, co, t] * x_np[b, ci, src]

    return dx, dw


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION 5 — SELF-TEST / VERIFICATION
# ═══════════════════════════════════════════════════════════════════════════

def run_verification(
    B=2, C_in=4, C_out=8, L=32, K=3, dilation=2, seed=42,
):
    """End-to-end verification of the Triton VJP against NumPy reference.

    Tests:
        1. Forward correctness  (Triton vs NumPy)
        2. Backward dx correctness
        3. Backward dw correctness
        4. Full jax.value_and_grad round-trip through JIT
        5. Dtype preservation (all float64)
        6. Causality check (Jacobian structure)

    Run this on an A100 node to validate before training.
    """
    print(f"╔══════════════════════════════════════════════════════════╗")
    print(f"║  Float64 Dilated Causal Conv — Triton VJP Verification ║")
    print(f"╠══════════════════════════════════════════════════════════╣")
    print(f"║  B={B}, C_in={C_in}, C_out={C_out}, L={L}, K={K}, d={dilation}")
    print(f"╚══════════════════════════════════════════════════════════╝")

    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((B, C_in, L)).astype(np.float64)
    w_np = rng.standard_normal((C_out, C_in, K)).astype(np.float64)
    dy_np = rng.standard_normal((B, C_out, L)).astype(np.float64)

    x_jax = jnp.array(x_np)
    w_jax = jnp.array(w_np)
    dy_jax = jnp.array(dy_np)

    # ── Test 1: Forward ──
    y_ref = _numpy_causal_conv_f64(x_np, w_np, dilation)
    y_tri = np.asarray(causal_conv_f64(x_jax, w_jax, dilation))

    fwd_err = np.max(np.abs(y_tri - y_ref))
    print(f"\n[1] Forward max|err|  = {fwd_err:.2e}  ", end="")
    print("✓" if fwd_err < 1e-12 else "✗ FAIL")

    # ── Test 2 & 3: Backward ──
    dx_ref, dw_ref = _numpy_causal_conv_bwd(x_np, w_np, dy_np, dilation)

    # Use JAX's VJP directly to get gradients
    _, vjp_fn = jax.vjp(lambda x, w: causal_conv_f64(x, w, dilation), x_jax, w_jax)
    dx_tri, dw_tri = vjp_fn(dy_jax)
    dx_tri, dw_tri = np.asarray(dx_tri), np.asarray(dw_tri)

    dx_err = np.max(np.abs(dx_tri - dx_ref))
    dw_err = np.max(np.abs(dw_tri - dw_ref))
    print(f"[2] Backward dx max|err| = {dx_err:.2e}  ", end="")
    print("✓" if dx_err < 1e-12 else "✗ FAIL")
    print(f"[3] Backward dw max|err| = {dw_err:.2e}  ", end="")
    print("✓" if dw_err < 1e-12 else "✗ FAIL")

    # ── Test 4: JIT round-trip ──
    @jax.jit
    def loss_and_grad(x, w):
        def loss_fn(x, w):
            y = causal_conv_f64(x, w, dilation)
            return jnp.sum(y ** 2)
        return jax.value_and_grad(loss_fn, argnums=(0, 1))(x, w)

    loss_val, (gx, gw) = loss_and_grad(x_jax, w_jax)
    print(f"[4] JIT value_and_grad  loss={float(loss_val):.6f}  ", end="")
    print("✓" if loss_val.dtype == jnp.float64 else "✗ FAIL")

    # ── Test 5: Dtype preservation ──
    dtypes_ok = all(
        arr.dtype == jnp.float64
        for arr in [jnp.array(y_tri), dx_tri, dw_tri, loss_val, gx, gw]
    )
    print(f"[5] All outputs float64 = {dtypes_ok}  ", end="")
    print("✓" if dtypes_ok else "✗ FAIL")

    # ── Test 6: Causality check (small instance) ──
    # Verify J[t, t'] = 0 for t' > t  (output t must not depend on input t'>t)
    if L <= 64 and C_in == 1 and C_out == 1:
        # Compute full Jacobian for single-channel case
        def fwd_1d(x_flat):
            x_r = x_flat.reshape(1, 1, -1)
            return causal_conv_f64(x_r, w_jax[:1, :1, :], dilation).reshape(-1)

        J = jax.jacobian(fwd_1d)(x_jax[0, 0, :])
        J_np = np.asarray(J)
        # Upper triangle (t' > t) must be zero
        upper = np.triu(J_np, k=1)
        causal_err = np.max(np.abs(upper))
        print(f"[6] Causality |upper(J)| = {causal_err:.2e}  ", end="")
        print("✓" if causal_err < 1e-15 else "✗ FAIL")
    else:
        print("[6] Causality check skipped (dims too large or multi-channel)")

    print("\n═══ Verification complete ═══\n")


# ── Entry point ──
if __name__ == "__main__":
    run_verification()
    # Also test with lattice-scale dilation (d=L for a 6×6 lattice flattened)
    run_verification(B=2, C_in=2, C_out=4, L=36, K=3, dilation=6)
