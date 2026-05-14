"""
src/models/ar_cnn.py — Decoupled Phase-Amplitude Autoregressive CNN (DPA-AR-NQS)
==================================================================================
Flax (linen) implementation of the DPA-AR-NQS architecture for solving the
2D J1-J2 frustrated antiferromagnetic Heisenberg model at J2/J1 = 0.5.

Architecture Overview:
    The wavefunction ψ(σ) = |ψ(σ)| · exp(i·arg ψ(σ)) is parameterized by two
    COMPLETELY DECOUPLED causal convolutional networks:

    1. Amplitude Head  →  log|ψ(σ)|   (real scalar)
       Stack of DilatedCausalConv1D + ELU activations.
       Exponentially increasing dilations (1, 2, 4, 8, ...) give each site
       a receptive field that spans the entire flattened 2D lattice.

    2. Phase Head  →  arg ψ(σ) ∈ [-π, π]   (real scalar)
       Separate stack of DilatedCausalConv1D + tanh activations.
       Tanh bounds intermediate features; the final output is scaled to [-π, π].

    The combined output is the complex log-wavefunction:
        log ψ(σ) = log_amp + 1j · phase

Hardware Routing:
    When dtype == float64, every convolution is routed through the custom Triton
    VJP (custom_vjp.causal_conv_f64) to bypass XLA's broken float64 backward pass.
    When dtype == float32, standard jax.lax.conv_general_dilated is used.

NetKet Interface:
    The __call__ method accepts spin configurations of shape (batch, N) where
    N = hilbert.size (the total number of lattice sites), and returns complex
    log-amplitudes of shape (batch,).
"""

from __future__ import annotations

import math
from typing import Sequence

import jax
import jax.numpy as jnp
import flax.linen as nn

# ── Import the Triton VJP kernel ────────────────────────────────────────────
# Ensure custom_vjp.py is on PYTHONPATH (e.g., the project root).
from .custom_vjp import causal_conv_f64


# ═══════════════════════════════════════════════════════════════════════════
#  DILATED CAUSAL CONV 1D  — Hardware-Routed Convolution Primitive
# ═══════════════════════════════════════════════════════════════════════════

class DilatedCausalConv1D(nn.Module):
    """1D dilated causal convolution with dtype-based hardware routing.

    For float64: routes to the custom Triton VJP (causal_conv_f64), which
    computes the backward pass entirely on A100 CUDA cores, bypassing XLA.

    For float32: falls back to jax.lax.conv_general_dilated with manual
    left-padding for causality.

    Attributes:
        features:    Number of output channels (C_out).
        kernel_size: Spatial extent of the convolutional filter.
        dilation:    Dilation factor. For a 2D L×L lattice flattened to 1D,
                     use d=1,2,4,...,L,L+1,... to reach across previous rows.
        use_bias:    Whether to add a learnable bias after convolution.
        dtype:       Computation dtype. float64 triggers the Triton path.
    """
    features: int
    kernel_size: int
    dilation: int = 1
    use_bias: bool = True
    dtype: jnp.dtype = jnp.float64

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply dilated causal convolution.

        Args:
            x: Input tensor of shape (B, C_in, L) in NCL format.

        Returns:
            Output tensor of shape (B, C_out, L) in NCL format.
        """
        C_in = x.shape[1]

        # ── Initialize convolutional kernel ──
        # Shape: (C_out, C_in, K) — standard for NCL / "OIH" layout.
        kernel = self.param(
            'kernel',
            nn.initializers.lecun_normal(),
            (self.features, C_in, self.kernel_size),
        )
        kernel = jnp.asarray(kernel, dtype=self.dtype)

        # ── Hardware routing based on dtype ──
        if self.dtype == jnp.float64:
            # ╔═══════════════════════════════════════════════════════╗
            # ║  TRITON PATH — XLA bypass for float64 VJP            ║
            # ║  dilation is passed as a Python int (nondiff_argnums) ║
            # ╚═══════════════════════════════════════════════════════╝
            y = causal_conv_f64(x, kernel, self.dilation)
        else:
            # ╔═══════════════════════════════════════════════════════╗
            # ║  XLA PATH — standard jax.lax for float32             ║
            # ╚═══════════════════════════════════════════════════════╝
            # Causal padding: left-pad by (K-1)*dilation so that output
            # at position t depends only on inputs at positions ≤ t.
            pad_width = (self.kernel_size - 1) * self.dilation
            x_padded = jnp.pad(x, ((0, 0), (0, 0), (pad_width, 0)))

            y = jax.lax.conv_general_dilated(
                lhs=x_padded,              # (B, C_in, L + pad)
                rhs=kernel,                 # (C_out, C_in, K)
                window_strides=(1,),
                padding='VALID',
                rhs_dilation=(self.dilation,),
                dimension_numbers=('NCH', 'OIH', 'NCH'),
            )

        # ── Optional bias: (C_out,) broadcast to (1, C_out, 1) ──
        if self.use_bias:
            bias = self.param(
                'bias',
                nn.initializers.zeros_init(),
                (self.features,),
            )
            bias = jnp.asarray(bias, dtype=self.dtype)
            y = y + bias[None, :, None]

        return y


# ═══════════════════════════════════════════════════════════════════════════
#  SPIN EMBEDDING — Maps discrete spin values to learned feature vectors
# ═══════════════════════════════════════════════════════════════════════════

class SpinEmbedding(nn.Module):
    """Projects scalar spin values (±1) into a dense feature space.

    Input:  (B, N) — raw spin configurations from the Hilbert space.
    Output: (B, features, N) — NCL format ready for causal convolution.

    This is a site-local operation (no inter-site communication), so it
    does not break the autoregressive property.
    """
    features: int
    dtype: jnp.dtype = jnp.float64

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        # x: (B, N) → (B, N, 1) for Dense
        x = x[..., None].astype(self.dtype)
        # Per-site linear projection: (B, N, 1) → (B, N, features)
        x = nn.Dense(
            self.features,
            dtype=self.dtype,
            param_dtype=self.dtype,
            kernel_init=nn.initializers.lecun_normal(),
        )(x)
        # Transpose to NCL format: (B, N, features) → (B, features, N)
        x = jnp.transpose(x, (0, 2, 1))
        return x


# ═══════════════════════════════════════════════════════════════════════════
#  DPA-AR-NQS — Full Decoupled Phase-Amplitude Architecture
# ═══════════════════════════════════════════════════════════════════════════

class DPA_AR_NQS(nn.Module):
    """Decoupled Phase-Amplitude Autoregressive Neural Quantum State.

    The wavefunction is parameterized as:
        log ψ(σ) = log_amp(σ) + i · phase(σ)

    where log_amp and phase are computed by entirely separate causal CNN
    stacks (no shared parameters). This decoupling is critical for frustrated
    magnets where the sign structure is highly non-trivial.

    Attributes:
        hilbert:       NetKet discrete Hilbert space (e.g., nk.hilbert.Spin).
        features:      Sequence of channel widths for each conv layer.
                       Example: (32, 64, 64, 32) creates 4-layer stacks.
        kernel_size:   Spatial kernel size for all conv layers.
        dtype:         Computation dtype. Use jnp.float64 for SR optimizer.
        embed_features: Width of the spin embedding layer. Defaults to
                       features[0] if not specified.
    """
    hilbert: object  # nk.hilbert.DiscreteHilbert — avoid hard import at class level
    features: Sequence[int] = (64, 64, 64, 64)
    kernel_size: int = 3
    dtype: jnp.dtype = jnp.float64
    embed_features: int | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        """Evaluate the log-wavefunction for a batch of spin configurations.

        Args:
            x: Spin configurations, shape (B, N) where N = hilbert.size.
               Values are ±1 for spin-1/2.

        Returns:
            Complex log-wavefunction, shape (B,):
                log ψ(σ) = log_amp(σ) + 1j · phase(σ)
        """
        N = self.hilbert.size
        n_features = self.features
        K = self.kernel_size
        dt = self.dtype
        embed_dim = self.embed_features or n_features[0]

        # ══════════════════════════════════════════════════════════════
        #  AMPLITUDE HEAD — Causal CNN with ELU activations
        # ══════════════════════════════════════════════════════════════
        # Embedding: (B, N) → (B, embed_dim, N)
        h_amp = SpinEmbedding(features=embed_dim, dtype=dt, name='amp_embed')(x)

        for i, feat in enumerate(n_features):
            # Exponentially increasing dilation: 1, 2, 4, 8, 16, ...
            # This creates a receptive field of 1 + (K-1) * Σ 2^i positions,
            # which grows exponentially — essential for spanning the full
            # flattened 2D lattice with O(log N) layers.
            dilation = 2 ** i
            h_amp = DilatedCausalConv1D(
                features=feat,
                kernel_size=K,
                dilation=dilation,
                dtype=dt,
                name=f'amp_conv_{i}',
            )(h_amp)
            h_amp = jax.nn.elu(h_amp)

        # Final 1×1 convolution projects to 1 channel (no dilation needed)
        h_amp = DilatedCausalConv1D(
            features=1,
            kernel_size=1,
            dilation=1,
            dtype=dt,
            name='amp_head',
        )(h_amp)
        # (B, 1, N) → sum over all sites → (B,) scalar log-amplitude
        log_amp = jnp.sum(h_amp, axis=(-2, -1))

        # ══════════════════════════════════════════════════════════════
        #  PHASE HEAD — Separate causal CNN with tanh activations
        # ══════════════════════════════════════════════════════════════
        # Completely independent embedding and parameters.
        # tanh activations bound intermediate features to (-1, 1),
        # preventing phase runaway during training.
        h_phase = SpinEmbedding(features=embed_dim, dtype=dt, name='phase_embed')(x)

        for i, feat in enumerate(n_features):
            dilation = 2 ** i
            h_phase = DilatedCausalConv1D(
                features=feat,
                kernel_size=K,
                dilation=dilation,
                dtype=dt,
                name=f'phase_conv_{i}',
            )(h_phase)
            h_phase = jnp.tanh(h_phase)

        # Final 1×1 projection
        h_phase = DilatedCausalConv1D(
            features=1,
            kernel_size=1,
            dilation=1,
            dtype=dt,
            name='phase_head',
        )(h_phase)
        # (B, 1, N) → sum over sites → (B,) raw phase value
        phase_raw = jnp.sum(h_phase, axis=(-2, -1))
        # Scale to [-π, π] using tanh saturation
        phase_val = jnp.pi * jnp.tanh(phase_raw)

        # ══════════════════════════════════════════════════════════════
        #  COMBINE → Complex log-wavefunction
        # ══════════════════════════════════════════════════════════════
        # log ψ(σ) = log|ψ(σ)| + i · arg ψ(σ)
        return log_amp + 1j * phase_val
