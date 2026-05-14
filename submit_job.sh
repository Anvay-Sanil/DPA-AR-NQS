#!/bin/bash
#══════════════════════════════════════════════════════════════════════════
#  submit_job.sh — SLURM Batch Script for DPA-AR-NQS Training
#══════════════════════════════════════════════════════════════════════════
#  Submits a single-GPU training job for the J1-J2 Heisenberg model
#  at J2/J1 = 0.5 using the DPA-AR-NQS architecture with Triton VJP
#  kernels on A100/H100 GPU nodes.
#
#  Usage:
#    sbatch submit_job.sh                  # Default: L=6
#    sbatch submit_job.sh 10               # Specify lattice size
#    for L in 6 8 10 12 14; do sbatch submit_job.sh $L; done  # Full sweep
#══════════════════════════════════════════════════════════════════════════

# ── Accept lattice size as CLI argument (default: 6) ──
L=${1:-6}

#SBATCH --job-name=nqs-j1j2-L${L}
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=slurm_logs/nqs_L%x_%j.out
#SBATCH --error=slurm_logs/nqs_L%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --signal=B:USR1@300

# ═══════════════════════════════════════════════════════════════════════
#  ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════

# ── JAX / XLA Configuration ──
# Strict float64: mandatory for SR CG solver Riemannian geometry
export JAX_ENABLE_X64=True

# Prevent JAX from pre-allocating the entire GPU memory.
# Triton kernels need their own CUDA memory outside XLA's pool.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Optional: limit XLA memory fraction if sharing node
# export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85

# Deterministic XLA compilation cache (speeds up restarts)
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
export JAX_COMPILATION_CACHE_DIR="${HOME}/.cache/jax_compilations"

# Triton cache (avoid recompilation across runs)
export TRITON_CACHE_DIR="${HOME}/.cache/triton"

# ── CUDA ──
# Ensure CUDA toolkit is visible (adjust for your cluster)
module load cuda/12.2 2>/dev/null || true
module load cudnn/8.9  2>/dev/null || true

# ── Python environment ──
# Activate your conda/venv environment (adjust path)
source "${HOME}/envs/nqs/bin/activate" 2>/dev/null || \
    conda activate nqs 2>/dev/null || true

# Create log directory
mkdir -p slurm_logs

# ═══════════════════════════════════════════════════════════════════════
#  PRE-FLIGHT CHECKS
# ═══════════════════════════════════════════════════════════════════════

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║           DPA-AR-NQS · SLURM Job Launched                  ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  Job ID     : ${SLURM_JOB_ID}"
echo "║  Node       : $(hostname)"
echo "║  GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "║  Lattice    : ${L}×${L}"
echo "║  Start time : $(date -Iseconds)"
echo "║  Wall limit : 48:00:00"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# Verify float64 is enabled
python -c "
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
assert jnp.float64 == jnp.array(1.0, dtype=jnp.float64).dtype, 'float64 DISABLED'
print(f'  ✓ JAX {jax.__version__} | float64 enabled | Device: {jax.devices()[0]}')
"

# ═══════════════════════════════════════════════════════════════════════
#  LAUNCH TRAINING
# ═══════════════════════════════════════════════════════════════════════

# Hyperparameter scaling by lattice size
case ${L} in
    6)  SAMPLES=4096;  FEATURES="64 64 64 64";       STEPS=5000;  LR=0.01  ;;
    8)  SAMPLES=4096;  FEATURES="64 64 64 64";       STEPS=8000;  LR=0.008 ;;
    10) SAMPLES=8192;  FEATURES="64 64 64 64 64";    STEPS=12000; LR=0.005 ;;
    12) SAMPLES=8192;  FEATURES="128 128 128 128 128"; STEPS=20000; LR=0.003 ;;
    14) SAMPLES=16384; FEATURES="128 128 128 128 128 128"; STEPS=30000; LR=0.002 ;;
    *)  echo "ERROR: Unsupported lattice size L=${L}"; exit 1 ;;
esac

echo "  Hyperparameters: samples=${SAMPLES}, features=[${FEATURES}], steps=${STEPS}, lr=${LR}"
echo ""

# ── Handle SLURM preemption signal (save checkpoint before kill) ──
handle_signal() {
    echo ""
    echo "  ⚠ SLURM signal received — job will be killed soon."
    echo "  ⚠ Checkpoint should already be saved (periodic checkpointing)."
    echo "  ⚠ Resubmit with: sbatch submit_job.sh ${L}"
    exit 0
}
trap handle_signal USR1 TERM

# ── Run ──
python main_training.py \
    --lattice-size ${L} \
    --features ${FEATURES} \
    --kernel-size 3 \
    --n-samples ${SAMPLES} \
    --n-chains 16 \
    --n-discard 100 \
    --lr ${LR} \
    --sr-diag-shift 0.01 \
    --n-steps ${STEPS} \
    --log-every 10 \
    --diag-every 200 \
    --ckpt-every 500 \
    --output-dir "results" \
    --seed 42

EXIT_CODE=$?

# ═══════════════════════════════════════════════════════════════════════
#  POST-FLIGHT
# ═══════════════════════════════════════════════════════════════════════

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "║  ✅  Training completed successfully                       ║"
else
    echo "║  ❌  Training exited with code ${EXIT_CODE}                         ║"
fi
echo "║  End time : $(date -Iseconds)"
echo "║  Results  : results/L${L}/"
echo "╚══════════════════════════════════════════════════════════════╝"

exit ${EXIT_CODE}
