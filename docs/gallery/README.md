# Diagnostics Gallery

Publication-quality plots generated from actual DPA-AR-NQS training runs.

> **⚠ Important:** These plots are generated from real Monte Carlo data, not synthetic samples.
> Run `main_training.py` before generating the gallery.

## Plots

### 1. CFT Scaling & Topological Collapse Proof

![CFT Scaling Collapse](cft_scaling_collapse.svg)

**What it shows:** The connected spin-spin correlator |C(r)| vs conformal chord distance d_chord(r) on log-log scales. A clean power-law decay (linear on log-log) indicates that the variational state preserves the emergent conformal symmetry of the frustrated Heisenberg model. The shaded band shows the 95% Bootstrap confidence interval on the scaling dimension Δ.

**What to look for:**
- R² > 0.95 → conformal symmetry intact
- Δ ≈ 0.125 → consistent with 2D Ising CFT universality class
- Narrow CI band → statistically robust estimate

### 2. SR Energy Variance Stability

![SR Energy Variance](sr_energy_variance.svg)

**What it shows:** The normalized energy variance σ²/E² vs training step, demonstrating the stability of the Stochastic Reconfiguration optimizer. A monotonically decreasing variance proves the SR optimizer is converging to the true ground state without destabilizing oscillations.

**What to look for:**
- Smooth, monotonic decrease → stable convergence
- Final σ²/E² < 10⁻⁴ → near-eigenstate precision
- No divergences or spikes → no optimizer instability

## Regenerating

```bash
# From real training data:
python scripts/generate_gallery.py --log results/L6/training_log.jsonl

# For UI formatting checks ONLY (synthetic data with warnings):
python scripts/generate_gallery.py --demo
```
