# DPA-AR-NQS

**Decoupled Phase-Amplitude Autoregressive Neural Quantum State for the 2D J₁-J₂ Frustrated Antiferromagnetic Heisenberg Model**

> A Triton-accelerated, float64-strict variational solver for the maximally frustrated regime (J₂/J₁ = 0.5), featuring matrix-free Stochastic Reconfiguration, conformal field theory diagnostics, and built-in topological collapse detection.

---

## The Problem

At J₂/J₁ = 0.5, the 2D square-lattice Heisenberg model enters a regime of **maximal geometric frustration** where competing nearest-neighbor and diagonal exchange interactions destroy conventional Néel order. The ground state wavefunction develops a **non-trivial, frustrated sign structure** that renders Marshall's sign rule inapplicable and forces any neural quantum state ansatz to explicitly resolve the complex phase of ψ(σ).

Standard approaches fail in two ways:
1. **Coupled architectures** entangle amplitude and phase learning, causing destructive interference between the two optimization objectives in the frustrated regime.
2. **First-order optimizers** (Adam, SGD) minimize energy while silently **destroying the conformal structure** of the wavefunction — a failure mode we term **Topological Collapse** (R² < 0.95 on the CFT scaling fit).

## The Solution

DPA-AR-NQS solves both problems:

### Decoupled Phase-Amplitude Architecture
The log-wavefunction is parameterized as:

$$\log\psi(\sigma) = \underbrace{\log|\psi(\sigma)|}_{\text{Amplitude Head}} + i \cdot \underbrace{\arg\psi(\sigma)}_{\text{Phase Head}}$$

Two **completely independent** causal CNN stacks — no shared parameters, no gradient crosstalk. The amplitude head uses ELU activations; the phase head uses tanh to bound intermediate features and prevent phase runaway.

### Triton VJP Engine (XLA Bypass)
XLA raises `NotImplementedError` for float64 convolution gradients on CUDA. We bypass XLA entirely with **hand-written OpenAI Triton kernels** for the full forward + backward pass of dilated causal convolutions, operating in strict float64 on A100 CUDA cores (19.5 TFLOPS FP64).

### Matrix-Free Stochastic Reconfiguration
The SR preconditioner uses the **Quantum Geometric Tensor** (Fubini-Study metric) to navigate the Stiefel manifold of variational parameters. The CG solver avoids explicit QGT materialization: O(N_params × N_samples) instead of O(N_params²). Float64 precision in the CG solver is **mandatory** — it protects the Riemannian geometry from numerical collapse.

### Topological Collapse Detection
Every N steps, the training loop extracts the CFT scaling dimension Δ from the spin-spin correlator C(r) via chord-length-corrected log-log regression. If R² drops below 0.95, the system flags **Topological Collapse** — the optimizer is lowering energy but destroying the conformal symmetry.

Error bars on Δ are computed via **Bootstrap resampling** (1000 resamples of the MC chain) with full non-linear error propagation, reporting 95% confidence intervals.

---

## Quickstart

### Option A: Native Environment
```bash
git clone https://github.com/Anvay-Sanil/DPA-AR-NQS.git
cd DPA-AR-NQS
pip install -r requirements.txt

# Validate against Exact Diagonalization (no GPU required)
python scripts/validate_vs_ed.py

# Train on a 6×6 lattice
python main_training.py --lattice-size 6 --n-steps 5000
```

### Option B: Singularity Container (HPC)
```bash
singularity build nqs_image.sif Singularity.def
singularity run --nv nqs_image.sif --lattice-size 10
```

### Option C: SLURM Batch
```bash
sbatch submit_job.sh 6        # Single lattice size
for L in 6 8 10 12 14; do sbatch submit_job.sh $L; done  # Full sweep
```

---

## Exact Diagonalization Validation

The `scripts/validate_vs_ed.py` script benchmarks the DPA-AR-NQS against NetKet's Lanczos ED solver on a 4×4 lattice (N=16, Hilbert dim = 65,536):

| Test | J₁ | J₂ | Purpose | Target |
|------|----|----|---------|--------|
| Sanity Check | 1.0 | 0.0 | Marshall-positive baseline | \|ΔE/E\| < 10⁻⁶ |
| **Frustration Proof** | 1.0 | **0.5** | **Proves phase head correctness** | \|ΔE/E\| < 10⁻⁶ |

```bash
python scripts/validate_vs_ed.py --steps 3000 --samples 4096
```

---

## Gallery

See [`docs/gallery/`](docs/gallery/) for publication-quality diagnostic plots generated from real training data.

| Plot | What It Proves |
|------|---------------|
| `cft_scaling_collapse.svg` | Power-law correlator decay → conformal symmetry intact |
| `sr_energy_variance.svg` | σ²/E² monotonically decreasing → SR optimizer stable |

---

## Repository Structure

```
DPA-AR-NQS/
├── main_training.py          # Phase 17 VMC orchestrator (SR + J1-J2)
├── submit_job.sh             # SLURM batch script for A100/H100 nodes
├── Singularity.def           # One-command HPC container build
├── requirements.txt          # Pinned dependencies
│
├── src/
│   ├── topology.py           # CFT scaling dimension + Bootstrap CI + collapse detection
│   ├── lattice_utils.py      # J1-J2 PBC geometry utilities
│   └── models/
│       ├── ar_cnn.py          # DPA-AR-NQS Flax module with hardware routing
│       └── custom_vjp.py      # Float64 Triton VJP kernels (XLA bypass)
│
├── scripts/
│   ├── validate_vs_ed.py      # ED validation (the Identity Certificate)
│   ├── generate_gallery.py    # Diagnostic plot generator
│   ├── phase16_adiabatic.py   # Archival: prior phase adiabatic ramp
│   └── phase17_compiler_test.py  # Standalone Triton kernel verification
│
└── docs/
    └── gallery/               # Publication-quality SVG diagnostics
```

## Technical Specifications

| Parameter | Value |
|-----------|-------|
| Precision | Strict float64 (Triton CUDA cores) |
| Optimizer | Matrix-Free SR via CG (no QGT materialization) |
| Architecture | Decoupled Phase-Amplitude Causal CNN |
| Dilation Schedule | Exponential: 1, 2, 4, 8, ..., L, L+1 |
| Target Hardware | NVIDIA A100 (19.5 TFLOPS FP64) |
| Lattice Sizes | 6×6 through 14×14 (PBC) |
| J₂/J₁ | 0.5 (maximally frustrated) |

## Citation

If you use this code in your research, please cite:

```bibtex
@software{sanil2026dpa,
  author = {Sanil, Anvay},
  title = {DPA-AR-NQS: Decoupled Phase-Amplitude Autoregressive Neural Quantum States},
  year = {2026},
  url = {https://github.com/Anvay-Sanil/DPA-AR-NQS}
}
```

## License

MIT — see [LICENSE](LICENSE).
